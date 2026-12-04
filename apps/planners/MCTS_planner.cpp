#include "../../domains/score_functions.h"
#include <math.h>
#include <stdlib.h>
#include <istream>
#include <boost/program_options.hpp>
#include "cpphop/loader.h"
#include "cpphop/cppMCTShop.h"
#include "cpphop/grapher.h"
#include <chrono>
#include <sstream>
namespace po = boost::program_options;

//"compiled" | "at_start" | "protected"; see PreconditionMode in typedefs.h.
static bool parse_precondition_mode(std::string const& s, PreconditionMode& out) {
  if (s == "compiled")  { out = PreconditionMode::Compiled;  return true; }
  if (s == "at_start")  { out = PreconditionMode::AtStart;   return true; }
  if (s == "protected") { out = PreconditionMode::Protected; return true; }
  return false;
}

using namespace std;

int main(int argc, char* argv[]) {
  int time_limit = 1000;
  int iterations = 0;
  int r = 5;
  double c = sqrt(2.0);
  int seed = 2022;
  int max_depth = kDefaultMaxRolloutDepth;
  int max_decisions = kDefaultMaxDecisions;
  std::string precondition_mode = "at_start";
  bool early_commit = true;
  bool lookahead = true;
  //Absolute, from the build configuration, so the default runs from anywhere.
  //The fallback is the old relative path, correct only from <source>/build.
#ifndef HTN_DOMAINS_DIR
#define HTN_DOMAINS_DIR "../domains"
#endif
  std::string dom_file = HTN_DOMAINS_DIR "/transport_domain.hddl";
  std::string prob_file = HTN_DOMAINS_DIR "/transport_problem.hddl";
  std::string score_fun = "delivery_one";
  bool graph = false;
  std::string graph_file = "";
  std::string graph_colour = "top";
  bool serve = false;
  try {
    po::options_description desc("Allowed options");
    desc.add_options()
      ("help,h", "produce help message")
      ("time_limit,T", po::value<int>(), "Time limit (in milliseconds) allowed for each search decision (int), default = 1000. A decision spends all of it unless every option but one is refuted first (see --early_commit)")
      ("iterations,i", po::value<int>(), "Bound each search decision by this many MCTS iterations rather than by --time_limit (int), default = 0: use the time limit. A time-limited run is not repeatable, since a busier machine fits fewer iterations into the same budget and may commit to a different plan; with this set, the plan is a function of the seed alone")
      ("simulations,r", po::value<int>(), "Number of simulations per MCTS cycle (int), default = 5")
      ("exp_param,c",po::value<double>(),"The exploration parameter for the planner (double), default = sqrt(2)")
      ("precondition_mode",po::value<std::string>(),"How method preconditions are read (string): at_start (default; must also hold at the method's first real action), protected (must hold throughout from the check to that action), or compiled (HDDL's own semantics, for conformance; accepts plans that break a precondition before the method starts)")
      ("early_commit",po::value<bool>(),"Commit a decision as soon as every option but one is refuted, rather than spending the rest of --time_limit on it (bool), default = true. It cannot change which option is taken")
      ("lookahead",po::value<bool>(),"Evaluate a method's precondition in the current state before building its network (bool), default = true: rollouts try the bindings that hold first, and bindings that provably cannot hold are dropped")
      ("max_decisions",po::value<int>(),"Backstop on the number of committed decisions before the planner gives up (int), default = 1000. It exists so that a search with no useful signal reports instead of running forever")
      ("max_depth",po::value<int>(),"Depth bound for a single rollout (int), default = 1000. Rollouts are a depth-first search, so a domain whose decomposition can cycle needs this to terminate; raise it if the planner reports rollouts stopping at the bound")
      ("dom_file,D", po::value<std::string>(),"domain file (string), default = transport_domain.hddl")
      ("prob_file,P",po::value<std::string>(),"problem file (string), default = transport_problem.hddl")
      ("score_fun,F",po::value<std::string>(),"name of score function (string), default = delivery_one")
      ("seed,s", po::value<int>(),"Random Seed (int)")
      ("graph,g",po::bool_switch()->default_value(false),"Draws the task hierarchy behind the returned plan, default = false")
      ("graph_file,f",po::value<std::string>(), "File for the graph (string); its extension picks the format: .png, .svg (with a tooltip per node), .pdf, .dot, or .json (the tree as data, no drawing). Default = <problem name>.png")
      ("graph_colour",po::value<std::string>(), "How the graph colours its nodes (string): top (default; by the top-level task each serves), none, or a type name, to colour by the object of that type a task involves (e.g. player)")
      ("serve",po::bool_switch()->default_value(false),"Stay running and plan one request a line from standard input: <domain file> TAB <problem file> TAB <seed>. Each reply is what a run with those files and seed prints, warnings and errors included, then a line \"@@END <exit status>\". Saves starting the process and loading its libraries for every plan, most of a short plan's cost. The other options apply to every request; --graph does not")
    ;

    po::variables_map vm;        
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);

    if (vm.count("help")) {
      std::cout << desc << std::endl;
      return 0;
    }

    if (vm.count("time_limit")) {
      time_limit = vm["time_limit"].as<int>();
    }

    if (vm.count("iterations")) {
      iterations = vm["iterations"].as<int>();
      if (iterations < 0) {
        std::cerr << "error: --iterations must not be negative\n";
        return 1;
      }
    }

    if (vm.count("simulations")) {
      r = vm["simulations"].as<int>();
    }

    if (vm.count("exp_param")) {
      c = vm["exp_param"].as<double>();
    }

    if (vm.count("max_depth")) {
      max_depth = vm["max_depth"].as<int>();
    }

    if (vm.count("max_decisions")) {
      max_decisions = vm["max_decisions"].as<int>();
    }

    if (vm.count("early_commit")) {
      early_commit = vm["early_commit"].as<bool>();
    }

    if (vm.count("lookahead")) {
      lookahead = vm["lookahead"].as<bool>();
    }

    if (vm.count("precondition_mode")) {
      precondition_mode = vm["precondition_mode"].as<std::string>();
    }

    if (vm.count("dom_file")) {
      dom_file = vm["dom_file"].as<std::string>();
    }

    if (vm.count("prob_file")) {
      prob_file = vm["prob_file"].as<std::string>();
    }

    if (vm.count("score_fun")) {
      score_fun = vm["score_fun"].as<std::string>();
    }

    if (vm.count("seed")) {
      seed = vm["seed"].as<int>();
    }

    if (vm.count("graph")) {
      graph = vm["graph"].as<bool>();
    }
    if (vm.count("graph_file")) {
      graph_file = vm["graph_file"].as<std::string>();
    }
    if (vm.count("graph_colour")) {
      graph_colour = vm["graph_colour"].as<std::string>();
    }
    serve = vm["serve"].as<bool>();
  }
  catch(std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  catch(...) {
    std::cerr << "error: exception of unknown type while parsing options!\n";
    return 1;
  }

  if (serve) {
    if (!scorers.contains(score_fun)) {
      std::cerr << "error: unknown score function \"" << score_fun << "\"" << std::endl;
      return 1;
    }
    //Everything a request prints goes to standard output, errors and warnings
    //included, so each reply is one block, ended by its status line.
    std::cerr.rdbuf(std::cout.rdbuf());
    std::string line;
    while (std::getline(std::cin, line)) {
      std::istringstream req(line);
      std::string dom, prob, seed_text;
      int status = 0;
      if (!std::getline(req, dom, '\t') || !std::getline(req, prob, '\t') || !std::getline(req, seed_text)) {
        std::cout << "error: a request is <domain file> TAB <problem file> TAB <seed>" << std::endl;
        status = 1;
      }
      else {
        try {
          std::vector<std::string> warnings;
          auto [domain,problem] = load(dom,prob,&warnings);
          for (auto const& w : warnings) {
            std::cout << "warning: " << w << "\n";
          }
          if (!parse_precondition_mode(precondition_mode,domain.precondition_mode)) {
            std::cout << "error: unknown --precondition_mode \"" << precondition_mode << "\"" << std::endl;
            status = 1;
          }
          else {
            if (problem.initM.get_head() != ":htn") {
              std::cout << "Problem class " << problem.initM.get_head() << " not recognized, defaulting to :htn problem class!" << std::endl;
            }
            auto start = std::chrono::high_resolution_clock::now();
            cppMCTShop(domain,problem,scorers[score_fun],time_limit,r,c,std::stoi(seed_text),iterations,max_depth,max_decisions,0,2,early_commit,lookahead);
            auto stop = std::chrono::high_resolution_clock::now();
            cout << "Time taken by planner: "
                 << std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count() << " microseconds" << endl;
          }
        }
        catch(std::exception& e) {
          std::cout << "error: " << e.what() << "\n";
          status = 1;
        }
        catch(...) {
          std::cout << "error: exception of unknown type!\n";
          status = 1;
        }
      }
      std::cout << "@@END " << status << std::endl;
    }
    return EXIT_SUCCESS;
  }

  //Loading, planning and graphing all throw on bad input (missing or malformed
  //domain and problem files, a domain the planner cannot make progress in).
  //Without this handler those escape main and the process aborts with no
  //usable message.
  try {
    if (!scorers.contains(score_fun)) {
      std::cerr << "error: unknown score function \"" << score_fun << "\". Available: ";
      bool first = true;
      for (auto const& [name,_] : scorers) {
        std::cerr << (first ? "" : ", ") << name;
        first = false;
      }
      std::cerr << std::endl;
      return 1;
    }

    std::vector<std::string> warnings;
    auto [domain,problem] = load(dom_file,prob_file,&warnings);
    for (auto const& w : warnings) {
      std::cerr << "warning: " << w << "\n";
    }
    if (!parse_precondition_mode(precondition_mode,domain.precondition_mode)) {
      std::cerr << "Unknown --precondition_mode \"" << precondition_mode
                << "\"; expected compiled, at_start or protected." << std::endl;
      return 1;
    }
    if (problem.initM.get_head() != ":htn") {
      std::cout << "Problem class " << problem.initM.get_head() << " not recognized, defaulting to :htn problem class!" << std::endl;
    }

    if (graph) {
      if (graph_file == "") {
        graph_file = problem.head + ".png";
      }
      //Checked before planning, so a bad file name fails at once rather than
      //after the whole search.
      task_graph::format_of(graph_file);
      auto start = std::chrono::high_resolution_clock::now();
      auto results = cppMCTShop(domain,problem,scorers[score_fun],time_limit,r,c,seed,iterations,max_depth,max_decisions,0,2,early_commit,lookahead);
      auto stop = std::chrono::high_resolution_clock::now();
      auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
      cout << "Time taken by planner: "
          << duration.count() << " microseconds" << endl;
      auto& end = results.t[results.end];
      GraphOptions opts;
      //problem.head is "__<name>__".
      std::string name = problem.head.size() > 4 ? problem.head.substr(2, problem.head.size() - 4)
                                                 : problem.head;
      opts.title = name + " (domain " + domain.head + ")";
      std::ostringstream score;
      score << domain.score(end.state,end.plan);
      opts.facts = {"score function " + score_fun + " = " + score.str(),
                    "precondition mode " + precondition_mode,
                    "seed " + std::to_string(seed),
                    iterations > 0 ? "-i " + std::to_string(iterations) + " iterations"
                                   : "-T " + std::to_string(time_limit) + " ms"};
      opts.colour_by = graph_colour;
      opts.objects = &problem.objects;
      generate_graph(end.plan,end.treeRoots,domain,results.tasktree,graph_file,opts);
      cout << "Graph written to " << graph_file << endl;
    }
    else {
      auto start = std::chrono::high_resolution_clock::now();
      cppMCTShop(domain,problem,scorers[score_fun],time_limit,r,c,seed,iterations,max_depth,max_decisions,0,2,early_commit,lookahead);
      auto stop = std::chrono::high_resolution_clock::now();
      auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
      cout << "Time taken by planner: "
          << duration.count() << " microseconds" << endl;
    }
  }
  catch(std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  catch(...) {
    std::cerr << "error: exception of unknown type!\n";
    return 1;
  }
  return EXIT_SUCCESS;
}
