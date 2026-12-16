#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>
#include <xeg/XEG.hpp>
#include <filesystem>
#include <unistd.h>

static std::string fixture(const char* name) {
  return std::string(XEG_TEST_DATA_DIR)+"/"+name+".json";
}

TEST_CASE("GPU tree retains legal witnesses at zero and rounded costs") {
  for (const char* name : {"tree_zero_cost_cycle", "tree_rounded_cost_cycle", "batch_then_direct_switch"}) {
    XEG graph; graph.read(fixture(name));
    const auto cpu = graph.run_cpu(1,0);
    for (int i = 0; i < 5; ++i) {
      auto result = graph.run_gpu(0,DagKernel::Block,64,512);
      DOCTEST_CHECK(result["seed_valid"] == true);
      DOCTEST_CHECK(result["validated"] == true);
      DOCTEST_CHECK(result["tree_cost"].get<double>() == doctest::Approx(cpu["tree_cost"].get<double>()));
      if (std::string(name) == "tree_zero_cost_cycle") {
        DOCTEST_CHECK(result["tree_dag_cost"] == 2);
        DOCTEST_CHECK(result["tree_cost"] == 4);
      }
    }
  }
}
TEST_CASE("GPU tree distinguishes overflow from missing witnesses") {
  // A repeated child doubles its tree cost but only contributes once to the DAG.
  nlohmann::json input;
  auto& nodes = input["nodes"];
  nodes["0"] = {{"op","x"},{"eclass",0},{"cost",0},{"children",nlohmann::json::array()}};
  for (int i = 1; i <= 1100; ++i)
    nodes[std::to_string(i)] = {{"op","f"},{"eclass",i},{"cost",1},{"children",{i-1,i-1}}};
  // Two productive alternatives tie at the limit. A self-loop must never win.
  nodes["alternative"] = {{"op","g"},{"eclass",1100},{"cost",1},{"children",{1099}}};
  nodes["self"] = {{"op","g"},{"eclass",1100},{"cost",0},{"children",{1100}}};
  nodes["cycle"] = {{"op","g"},{"eclass",1101},{"cost",0},{"children",{1023,1023,1101}}};
  const auto path = std::filesystem::temp_directory_path() /
      ("xeg_tree_cost_" + std::to_string(getpid()) + ".json");
  XEG graph;
  auto read = [&](std::vector<int> roots) {
    input["root_eclasses"] = roots;
    { std::ofstream out(path); out << input; DOCTEST_REQUIRE(out.good()); }
    graph.read(path.string());
    std::filesystem::remove(path);
  };
  read({1023});
  auto result = graph.run_gpu(0);
  DOCTEST_CHECK(result["tree_cost"] == std::ldexp(1.0,1023));
  DOCTEST_CHECK(result["tree_cost_at_limit"] == false);
  for (int depth : {1023,1024,1100}) {
    if (depth == 1023) read({1023,1023});
    else read({depth});
    result = graph.run_gpu(30,DagKernel::Block,64,512,1);
    DOCTEST_CHECK(result["tree_cost_at_limit"] == true);
    DOCTEST_CHECK(result["tree_cost"] == std::numeric_limits<double>::max());
    DOCTEST_CHECK(result["tree_dag_cost"] == depth);
    DOCTEST_CHECK(result["solution"]["objective"] == depth);
  }
  read({1100,1101});
  DOCTEST_CHECK_THROWS_WITH(graph.run_gpu(0),"GPU tree has no finite witness for every root");
}

TEST_CASE("GPU CP-SAT shares checked model and fallback with CPU") {
  XEG graph; graph.read(fixture("cpu_shared_choice"));
  for (const auto kernel : {DagKernel::Thread,DagKernel::Warp,DagKernel::Block}) {
    const uint32_t threads = kernel == DagKernel::Thread ? 1 : 64;
    const uint32_t bits = kernel == DagKernel::Thread ? 0 : 512;
    auto result = graph.run_gpu(30,kernel,threads,bits,1,0.05);
    DOCTEST_CHECK(result["solution"]["objective"] == 6);
    DOCTEST_CHECK(result["solution"]["validated"] == true);
    DOCTEST_CHECK(result["solver"]["level_constraints"] == false);
  }
  graph.read(fixture("batch_then_direct_switch"));
  auto result = graph.run_gpu(30,DagKernel::Block,64,512,1,1e-12);
  DOCTEST_CHECK(result["solver"]["status"] == "UNKNOWN");
  DOCTEST_CHECK(result["solution"]["source"] == "tree_fallback");
  DOCTEST_CHECK(result["solution"]["objective"] == result["tree_dag_cost"]);
  DOCTEST_CHECK_THROWS_AS(graph.run_gpu(30,DagKernel::Thread,1,0,8,1),std::invalid_argument);
}
TEST_CASE("Repeated GPU extraction releases device buffers") {
  XEG graph; graph.read(fixture("batch_then_direct_switch"));
  graph.run_gpu(0,DagKernel::Block,64,512);
  size_t before = 0, after = 0, total = 0;
  DOCTEST_REQUIRE(cudaMemGetInfo(&before,&total) == cudaSuccess);
  for (int i = 0; i < 8; ++i) graph.run_gpu(0,DagKernel::Block,64,512);
  DOCTEST_REQUIRE(cudaMemGetInfo(&after,&total) == cudaSuccess);
  DOCTEST_CHECK(after + 65536 >= before);
}

TEST_CASE("GPU runtime batch and levelization options preserve legal solutions") {
  XEG graph; graph.read(fixture("cpu_shared_choice"));
  for (const auto kernel : {DagKernel::Thread, DagKernel::Warp, DagKernel::Block}) {
    for (const uint32_t batch : {1u, 7u, 64u}) {
      xeg::GpuDagOptions options;
      options.exact_batch_size = batch;
      options.bitmap_batch_size = batch;
      options.low_activity_minimum_iterations = 2;
      options.low_activity_patience = 1;
      options.low_activity_percent = 10;
      options.bitmap_max_direct_iterations = 2;
      options.hybrid_levelization = batch != 7;
      options.persistent_small_levels = 1;
      options.persistent_threads = 64;
      options.insertion_policy = batch == 1 ? 0 : batch == 7 ? 1 : 2;
      const auto result = graph.run_gpu(30, kernel, kernel == DagKernel::Thread ? 1 : 64,
        kernel == DagKernel::Thread ? 0 : 512, 1, 0.05, options);
      DOCTEST_CHECK(result["validated"] == true);
      DOCTEST_CHECK(result["solution"]["objective"] == 6);
      DOCTEST_CHECK(result["dag_options"] == options.to_json());
    }
  }
}
