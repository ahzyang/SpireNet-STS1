// Public OBS3 entity counts before policy_mask. Mirrors spire1.fast.lengths.
// Reading each state once avoids allocating partial boolean matrices in NumPy.
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

template<int First, int Rows, int Stride>
inline int present(const float* x) {
    int count = 0;
    for (int i = 0; i < Rows; ++i) count += x[First + i * Stride] > 0.f;
    return count;
}

static py::tuple lengths(py::array_t<float, py::array::c_style> obs,
                         py::array_t<bool, py::array::c_style> legal) {
    if (obs.ndim() != 2 || obs.shape(1) != 1761 || legal.ndim() != 2 ||
        legal.shape(1) != 146 || legal.shape(0) != obs.shape(0))
        throw std::invalid_argument("Expected contiguous public OBS3 observations and legal masks");
    const auto n = obs.shape(0);
    // An explicit shape avoids the zero-stride scalar constructor in pybind11 2.7.
    const std::vector<py::ssize_t> shape{n};
    py::array_t<std::int32_t> entities(shape), actions(shape);
    auto *e = entities.mutable_data(), *a = actions.mutable_data();
    auto *states = obs.data();
    auto *masks = legal.data();
    {
        py::gil_scoped_release free;
        for (py::ssize_t row = 0; row < n; ++row) {
            const auto *x = states + row * 1761;
            int count = 2 + present<993, 5, 52>(x) + present<1253, 10, 6>(x)
                          + present<17, 5, 1>(x) + present<322, 64, 6>(x)
                          + present<706, 96, 2>(x) + present<32, 40, 2>(x);
            for (int r = 0; r < 15; ++r) {
                bool any = false;
                for (int j = 0; j < 14; ++j) any |= x[112 + r * 14 + j] != 0.f;
                count += any;
            }
            for (int p = 0; p < 3; ++p) {
                bool any = false;
                for (int j = 0; j < 64; ++j) any |= x[1313 + p * 128 + j * 2] > 0.f;
                count += any;
            }
            int choices = 0;
            for (int j = 0; j < 146; ++j) choices += masks[row * 146 + j];
            e[row] = count;
            a[row] = choices;
        }
    }
    return py::make_tuple(entities, actions);
}

PYBIND11_MODULE(_solo_lengths, m) {
    m.def("lengths", &lengths, py::arg("obs").noconvert(), py::arg("legal").noconvert());
}
