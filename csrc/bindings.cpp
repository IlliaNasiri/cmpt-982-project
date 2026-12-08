// Host entry points. Single head, FP32, head dim 64 or 128, scale 1/sqrt(d).
// Block-sparse mode: the mask is split into 64x64 blocks (fa::MASK_BLOCK); a kept block keeps all its entries.
//   q_ptr/q_idx (CSR, by query block): kept key blocks of each query block.   Used by the forward.
//   k_ptr/k_idx (CSC, by key block)  : query blocks that keep each key block.  Used by the backward.
// Pass none of them for dense attention. A query row with no kept block gets O = 0, lse = -inf, dQ = 0.
#include <torch/extension.h>
#include <vector>

using OptT = c10::optional<at::Tensor>;

// returns {O, lse}; lse[i] = log sum_j exp(scale * q_i . k_j) over kept keys
std::vector<at::Tensor> fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                            const OptT& q_ptr, const OptT& q_idx);

// returns {dQ, dK, dV}
std::vector<at::Tensor> bwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                            const at::Tensor& o, const at::Tensor& lse, const at::Tensor& dout,
                            const OptT& q_ptr, const OptT& q_idx, const OptT& k_ptr, const OptT& k_idx);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &fwd, "FlashAttention forward -> (O, lse)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("q_ptr") = py::none(), py::arg("q_idx") = py::none());
    m.def("bwd", &bwd, "FlashAttention backward -> (dQ, dK, dV)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("o"), py::arg("lse"), py::arg("dout"),
          py::arg("q_ptr") = py::none(), py::arg("q_idx") = py::none(),
          py::arg("k_ptr") = py::none(), py::arg("k_idx") = py::none());
}
