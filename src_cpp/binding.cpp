#include "car.h"
#include "matrix.h"
#include "neural_net.h"
#include "simulation.h"
#include "track.h"
#include "trainer.h"
#include "vec2.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(nn_engine, m) {
  m.doc() = "NN-Racing engine: physics, sensing and neuroevolution in C++";

  py::class_<Vec2>(m, "Vec2")
      .def(py::init<float, float>(), py::arg("x"), py::arg("y"))
      .def_readwrite("x", &Vec2::x)
      .def_readwrite("y", &Vec2::y)
      .def("as_tuple", [](const Vec2 &v) { return py::make_tuple(v.x, v.y); })
      .def("__repr__", [](const Vec2 &v) {
        return "Vec2(" + std::to_string(v.x) + ", " + std::to_string(v.y) + ")";
      });

  py::class_<Matrix>(m, "Matrix")
      .def(py::init<int, int>(), py::arg("rows"), py::arg("cols"))
      .def(py::init<int, int, std::vector<float>>(), py::arg("rows"),
           py::arg("cols"), py::arg("data"))
      .def("print", &Matrix::print)
      .def("get_rows", &Matrix::get_rows)
      .def("get_columns", &Matrix::get_columns)
      .def("get_data", &Matrix::get_data);

  py::class_<Checkpoint>(m, "Checkpoint")
      .def_readonly("a", &Checkpoint::a)
      .def_readonly("b", &Checkpoint::b);

  py::class_<Track>(m, "Track")
      .def(py::init<const std::string &, const std::string &>(),
           py::arg("mask_path"), py::arg("data_path"))
      .def_property_readonly("width", &Track::get_width)
      .def_property_readonly("height", &Track::get_height)
      .def_property_readonly("spawn", &Track::get_spawn)
      .def_property_readonly("spawn_angle", &Track::get_spawn_angle)
      .def_property_readonly("checkpoints", &Track::get_checkpoints)
      .def("is_wall", py::overload_cast<int, int>(&Track::is_wall, py::const_),
           py::arg("x"), py::arg("y"))
      .def("raycast", &Track::raycast, py::arg("origin"), py::arg("angle_deg"),
           py::arg("max_dist"));

  py::class_<CarConfig>(m, "CarConfig")
      .def(py::init<>())
      .def_readwrite("body_length", &CarConfig::body_length)
      .def_readwrite("body_width", &CarConfig::body_width)
      .def_readwrite("accel_scale", &CarConfig::accel_scale)
      .def_readwrite("friction", &CarConfig::friction)
      .def_readwrite("max_speed", &CarConfig::max_speed)
      .def_readwrite("min_speed", &CarConfig::min_speed)
      .def_readwrite("steer_scale", &CarConfig::steer_scale)
      .def_readwrite("bounce", &CarConfig::bounce)
      .def_readwrite("sensor_count", &CarConfig::sensor_count)
      .def_readwrite("sensor_fov", &CarConfig::sensor_fov)
      .def_readwrite("sensor_range", &CarConfig::sensor_range)
      .def_readwrite("checkpoint_radius", &CarConfig::checkpoint_radius)
      .def_property_readonly("input_size", &CarConfig::input_size)
      .def("sensor_angle", &CarConfig::sensor_angle, py::arg("index"));

  py::class_<Car>(m, "Car")
      .def_readonly("pos", &Car::pos)
      .def_readonly("angle", &Car::angle)
      .def_readonly("speed", &Car::speed)
      .def_readonly("alive", &Car::alive)
      .def_readonly("collided", &Car::collided)
      .def_readonly("ticks", &Car::ticks)
      .def_readonly("cp_index", &Car::cp_index)
      .def_readonly("cp_passed", &Car::cp_passed)
      .def_readonly("laps", &Car::laps)
      .def_readonly("fitness", &Car::fitness)
      .def_readonly("sensors", &Car::sensors)
      .def_readonly("sensor_points", &Car::sensor_points)
      .def("corners", [](const Car &car, const CarConfig &cfg) {
        Vec2 c[4];
        car.corners(cfg, c);
        return py::make_tuple(py::make_tuple(c[0].x, c[0].y),
                              py::make_tuple(c[1].x, c[1].y),
                              py::make_tuple(c[2].x, c[2].y),
                              py::make_tuple(c[3].x, c[3].y));
      }, py::arg("config"));

  py::class_<NeuralNet>(m, "NeuralNet")
      .def(py::init<const std::vector<int> &>(), py::arg("topology"))
      .def_property_readonly("topology", &NeuralNet::get_topology)
      .def_property_readonly("input_size", &NeuralNet::input_size)
      .def_property_readonly("output_size", &NeuralNet::output_size)
      .def("forward",
           py::overload_cast<const std::vector<float> &>(&NeuralNet::forward,
                                                         py::const_),
           py::arg("input"))
      .def("randomize",
           py::overload_cast<uint32_t>(&NeuralNet::randomize), py::arg("seed"))
      .def("flatten", &NeuralNet::flatten)
      .def("save", &NeuralNet::save, py::arg("path"))
      .def_static("load", &NeuralNet::load, py::arg("path"));

  py::class_<SimConfig>(m, "SimConfig")
      .def(py::init<>())
      .def_readwrite("max_ticks", &SimConfig::max_ticks)
      .def_readwrite("stall_ticks", &SimConfig::stall_ticks)
      .def_readwrite("progress_weight", &SimConfig::progress_weight)
      .def_readwrite("time_penalty", &SimConfig::time_penalty);

  py::class_<Simulation>(m, "Simulation")
      .def(py::init<const Track &, const CarConfig &, const SimConfig &>(),
           py::arg("track"), py::arg("car_config"), py::arg("sim_config"),
           py::keep_alive<1, 2>())
      .def("reset", &Simulation::reset, py::arg("population"))
      .def("step", &Simulation::step)
      .def("run_parallel", &Simulation::run_parallel,
           py::call_guard<py::gil_scoped_release>())
      .def("get_car",
           [](const Simulation &s, int i) -> const Car & {
             if (i < 0 || i >= s.car_count())
               throw py::index_error("car index out of range");
             return s.get_cars()[(size_t)i];
           },
           py::arg("index"), py::return_value_policy::reference_internal)
      .def_property_readonly("cars", &Simulation::get_cars)
      .def_property_readonly("car_count", &Simulation::car_count)
      .def_property_readonly("tick", &Simulation::get_tick)
      .def_property_readonly("alive_count", &Simulation::alive_count)
      .def_property_readonly("done", &Simulation::done)
      .def_property_readonly("best_index", &Simulation::best_index);

  py::class_<TrainConfig>(m, "TrainConfig")
      .def(py::init<>())
      .def_readwrite("population", &TrainConfig::population)
      .def_readwrite("hidden_layers", &TrainConfig::hidden_layers)
      .def_readwrite("elite_count", &TrainConfig::elite_count)
      .def_readwrite("tournament_size", &TrainConfig::tournament_size)
      .def_readwrite("mutation_rate", &TrainConfig::mutation_rate)
      .def_readwrite("mutation_strength", &TrainConfig::mutation_strength)
      .def_readwrite("seed", &TrainConfig::seed);

  py::class_<GenerationStats>(m, "GenerationStats")
      .def_readonly("generation", &GenerationStats::generation)
      .def_readonly("best_fitness", &GenerationStats::best_fitness)
      .def_readonly("mean_fitness", &GenerationStats::mean_fitness)
      .def_readonly("best_checkpoints", &GenerationStats::best_checkpoints)
      .def_readonly("best_laps", &GenerationStats::best_laps)
      .def_readonly("best_ticks", &GenerationStats::best_ticks);

  py::class_<Trainer>(m, "Trainer")
      .def(py::init<const Track &, const CarConfig &, const SimConfig &,
                    const TrainConfig &>(),
           py::arg("track"), py::arg("car_config"), py::arg("sim_config"),
           py::arg("train_config"), py::keep_alive<1, 2>())
      .def("begin_generation", &Trainer::begin_generation)
      .def("step", &Trainer::step)
      .def("end_generation", &Trainer::end_generation)
      .def("run_generation", &Trainer::run_generation,
           py::call_guard<py::gil_scoped_release>())
      .def("save_best", &Trainer::save_best, py::arg("path"))
      .def("seed_from", &Trainer::seed_from, py::arg("net"))
      .def_property_readonly("generation", &Trainer::get_generation)
      .def_property_readonly("stats", &Trainer::last_stats,
                             py::return_value_policy::reference_internal)
      .def_property_readonly("best_fitness_ever", &Trainer::best_fitness_ever)
      .def_property_readonly("best_net", &Trainer::best_net,
                             py::return_value_policy::reference_internal)
      .def_property_readonly(
          "simulation", py::overload_cast<>(&Trainer::get_simulation),
          py::return_value_policy::reference_internal);
}
