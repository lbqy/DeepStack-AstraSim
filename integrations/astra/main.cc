// SPDX-License-Identifier: MIT
// Adapted from ASTRA-sim's analytical frontend; see LICENSE.astra-sim.
#include "MeshTopology.hh"

#include "astra-sim/common/Logging.hh"
#include "astra-sim/system/Sys.hh"
#include "common/CmdLineParser.hh"
#include "congestion_aware/CongestionAwareNetworkApi.hh"
#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <remote_memory_backend/analytical/AnalyticalRemoteMemory.hh>
#include <json/json.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace AstraSim;
using namespace Analytical;
using namespace AstraSimAnalytical;
using namespace AstraSimAnalyticalCongestionAware;
using namespace NetworkAnalytical;

class RecordingNetworkApi final : public CongestionAwareNetworkApi {
  public:
    RecordingNetworkApi(int rank, std::shared_ptr<MeshTopology> mesh)
        : CongestionAwareNetworkApi(rank), mesh_(std::move(mesh)) {}
    int sim_send(void* buffer, uint64_t count, int type, int dst, int tag,
                 sim_request* request, void (*handler)(void*), void* argument) override {
        sent_bytes += count;
        mesh_link_bytes += count * (mesh_->route(sim_comm_get_rank(), dst).size() - 1);
        return CongestionAwareNetworkApi::sim_send(buffer, count, type, dst, tag,
                                                   request, handler, argument);
    }
    void sim_notify_finished() override {
        finished = true;
        finish_ns = static_cast<uint64_t>(sim_get_time().time_val);
    }
    bool finished = false;
    uint64_t finish_ns = 0;
    uint64_t sent_bytes = 0;
    uint64_t mesh_link_bytes = 0;
  private:
    std::shared_ptr<MeshTopology> mesh_;
};

static size_t count_trace_nodes(const std::string& filename) {
    std::ifstream input(filename, std::ios::binary);
    google::protobuf::io::IstreamInputStream raw(&input);
    google::protobuf::io::CodedInputStream stream(&raw);
    uint32_t length = 0;
    if (!stream.ReadVarint32(&length) || !stream.Skip(length)) {
        throw std::runtime_error("Cannot read trace metadata: " + filename);
    }
    size_t count = 0;
    while (stream.ReadVarint32(&length)) {
        if (!stream.Skip(length)) {
            throw std::runtime_error("Truncated trace node: " + filename);
        }
        ++count;
    }
    return count;
}

int main(int argc, char* argv[]) {
    auto args = CmdLineParser(argv[0]);
    args.get_options().add_options()("result-file", "Machine-readable result JSON",
                                    cxxopts::value<std::string>());
    args.parse(argc, argv);
    std::ifstream network_input(args.get<std::string>("network-configuration"));
    nlohmann::json network;
    network_input >> network;
    const auto result_file = args.get<std::string>("result-file");
    std::ifstream system_input(args.get<std::string>("system-configuration"));
    nlohmann::json system_config;
    system_input >> system_config;
    if (system_config.value("roofline-enabled", 0) != 0 ||
        system_config.value("replay-only", 0) != 0 ||
        system_config.at("preferred-dataset-splits").get<int>() != 4) {
        throw std::invalid_argument("Mesh runner requires roofline/replay disabled and four dataset splits");
    }
    for (const auto* name : {"all-reduce-implementation", "all-gather-implementation",
                             "reduce-scatter-implementation"}) {
        if (system_config.at(name) != nlohmann::json::array({"ring"})) {
            throw std::invalid_argument("Mesh runner requires one logical ring dimension");
        }
    }

    LoggerFactory::init(args.get<std::string>("logging-configuration"),
                        args.get<std::string>("logging-folder"));
    auto queue = std::make_shared<EventQueue>();
    NetworkAnalyticalCongestionAware::Topology::set_event_queue(queue);
    auto topology = std::make_shared<MeshTopology>(
        network.at("rows").get<int>(), network.at("cols").get<int>(),
        network.at("bandwidth_gbyteps").get<double>(),
        network.at("latency_ns").get<double>());
    CongestionAwareNetworkApi::set_event_queue(queue);
    CongestionAwareNetworkApi::set_topology(topology);
    auto memory = std::make_unique<AnalyticalRemoteMemory>(
        args.get<std::string>("remote-memory-configuration"));
    std::vector<std::unique_ptr<RecordingNetworkApi>> apis;
    std::vector<std::unique_ptr<Sys>> systems;
    std::vector<size_t> expected_nodes;
    const int n = topology->get_npus_count();
    for (int rank = 0; rank < n; ++rank) {
        expected_nodes.push_back(count_trace_nodes(args.get<std::string>("workload-configuration") +
                                                   "." + std::to_string(rank) + ".et"));
        apis.push_back(std::make_unique<RecordingNetworkApi>(rank, topology));
        systems.push_back(std::make_unique<Sys>(
            rank, args.get<std::string>("workload-configuration"),
            args.get<std::string>("comm-group-configuration"),
            args.get<std::string>("system-configuration"), memory.get(),
            apis.back().get(), topology->get_npus_count_per_dim(),
            std::vector<int>{args.get<int>("num-queues-per-dim")},
            args.get<double>("injection-scale"), args.get<double>("comm-scale"),
            args.get<bool>("rendezvous-protocol")));
    }
    for (auto& system : systems) {
        system->workload->fire();
    }
    while (!queue->finished()) {
        queue->proceed();
    }
    nlohmann::json result = {{"backend", "astra-analytical-mesh"},
                             {"astra_commit", "4ce9ecfe746a3ee5fe47559a11d91644d641fa7f"},
                             {"network", network},
                             {"makespan_ns", 0}, {"ranks", nlohmann::json::array()}};
    uint64_t makespan = 0;
    uint64_t total_sent_bytes = 0;
    uint64_t total_mesh_link_bytes = 0;
    for (int rank = 0; rank < n; ++rank) {
        if (!apis[rank]->finished || !systems[rank]->workload->is_finished) {
            std::cerr << "Event queue exhausted before rank " << rank << " finished\n";
            return 2;
        }
        const auto& node_statistics = systems[rank]->workload->stats->get_operator_statistics();
        if (node_statistics.size() != expected_nodes[rank] ||
            std::any_of(node_statistics.begin(), node_statistics.end(), [](const auto& entry) {
                return entry.second.end_time == Statistics::OperatorStatistics::INVALID_TICK;
            })) {
            std::cerr << "Rank " << rank << " did not complete every trace node\n";
            return 2;
        }
        const uint64_t compute = systems[rank]->workload->hw_resource->tics_gpu_ops;
        const uint64_t finish = apis[rank]->finish_ns;
        result["ranks"].push_back({{"rank", rank}, {"finish_ns", finish},
                                  {"compute_ns", compute},
                                  {"exposed_communication_ns", finish - compute},
                                  {"sent_bytes", apis[rank]->sent_bytes},
                                  {"mesh_link_bytes", apis[rank]->mesh_link_bytes}});
        makespan = std::max(makespan, finish);
        total_sent_bytes += apis[rank]->sent_bytes;
        total_mesh_link_bytes += apis[rank]->mesh_link_bytes;
    }
    result["makespan_ns"] = makespan;
    result["sent_bytes"] = total_sent_bytes;
    result["mesh_link_bytes"] = total_mesh_link_bytes;
    std::ofstream output(result_file);
    if (!output) {
        throw std::runtime_error("Cannot open result file: " + result_file);
    }
    output << result.dump(2) << '\n';
    systems.clear();
    LoggerFactory::shutdown();
    return 0;
}
