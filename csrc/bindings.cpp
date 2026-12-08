#include "flash_attn.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &fwd, "FlashAttention forward -> (O, lse)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("q_ptr") = py::none(), py::arg("q_idx") = py::none());
    m.def("fwd_cute", &fwd_cute, "tensor-core (3xTF32, CuTe) FlashAttention forward -> (O, lse)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("q_ptr") = py::none(), py::arg("q_idx") = py::none(),
          py::arg("Bc") = 0, py::arg("heavy_first") = true);
    m.def("bwd", &bwd, "FlashAttention backward -> (dQ, dK, dV)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("o"), py::arg("lse"), py::arg("dout"),
          py::arg("q_ptr") = py::none(), py::arg("q_idx") = py::none(),
          py::arg("k_ptr") = py::none(), py::arg("k_idx") = py::none());
    m.def("bwd_cute", &bwd_cute, "tensor-core (3xTF32, CuTe) FlashAttention backward -> (dQ, dK, dV)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("o"), py::arg("lse"), py::arg("dout"),
          py::arg("q_ptr") = py::none(), py::arg("q_idx") = py::none(),
          py::arg("k_ptr") = py::none(), py::arg("k_idx") = py::none());
}
