inline void pack(std::vector<int> &p, const CudaOperationGeometry::Resize &g) {
    pack(p, g.c);
    pack(p, g.ih);
    pack(p, g.iw);
    pack(p, g.oh);
    pack(p, g.ow);
    pack(p, g.sh);
    pack(p, g.sw);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::Pool &g) {
    pack(p, g.c);
    pack(p, g.h);
    pack(p, g.w);
    pack(p, g.kh);
    pack(p, g.kw);
    pack(p, g.sh);
    pack(p, g.sw);
    pack(p, g.ph);
    pack(p, g.pw);
    pack(p, g.oh);
    pack(p, g.ow);
    pack(p, g.maximum);
    pack(p, g.token);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::Projection &g) {
    pack(p, g.mode);
    pack(p, g.dim);
    pack(p, g.vocab);
    pack(p, g.pad);
    pack(p, g.rows);
    pack(p, g.ids);
    pack(p, g.features);
    pack(p, g.second);
    pack(p, g.prefix);
    pack(p, g.output);
    pack(p, g.parameters);
    pack(p, g.bias);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::ExtendedConv &g) {
    pack(p, g.mode);
    pack(p, g.ic);
    pack(p, g.oc);
    pack(p, g.h);
    pack(p, g.w);
    pack(p, g.kh);
    pack(p, g.kw);
    pack(p, g.stride);
    pack(p, g.pad);
    pack(p, g.oh);
    pack(p, g.ow);
    pack(p, g.parameters);
    pack(p, g.bias);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::BatchNorm &g) {
    pack(p, g.channels);
    pack(p, g.spatial);
    pack(p, g.batch);
    pack(p, g.affine);
    pack(p, g.bias);
    pack(p, g.running);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::Attention &g) {
    pack(p, g.ed);
    pack(p, g.ked);
    pack(p, g.heads);
    pack(p, g.q);
    pack(p, g.k);
    pack(p, g.cross);
    pack(p, g.causal);
    pack(p, g.qbias);
    pack(p, g.obias);
    pack(p, g.mainParameters);
    pack(p, g.output);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::Recurrent &g) {
    pack(p, g.steps);
    pack(p, g.input);
    pack(p, g.hidden);
    pack(p, g.gates);
    pack(p, g.parameters);
    pack(p, g.workspace);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::ConvND &g) {
    pack(p, g.batch);
    pack(p, g.ic);
    pack(p, g.oc);
    pack(p, g.ig);
    pack(p, g.og);
    pack(p, g.i0);
    pack(p, g.i1);
    pack(p, g.i2);
    pack(p, g.i3);
    pack(p, g.o0);
    pack(p, g.o1);
    pack(p, g.o2);
    pack(p, g.o3);
    pack(p, g.k0);
    pack(p, g.k1);
    pack(p, g.k2);
    pack(p, g.k3);
    pack(p, g.s0);
    pack(p, g.s1);
    pack(p, g.s2);
    pack(p, g.s3);
    pack(p, g.p0);
    pack(p, g.p1);
    pack(p, g.p2);
    pack(p, g.p3);
    pack(p, g.d0);
    pack(p, g.d1);
    pack(p, g.d2);
    pack(p, g.d3);
    pack(p, g.input_spatial);
    pack(p, g.output_spatial);
    pack(p, g.kernel_spatial);
    pack(p, g.parameters);
    pack(p, g.bias);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::CausalSequence &g) {
    pack(p, g.steps);
    pack(p, g.channels);
    pack(p, g.taps);
    pack(p, g.dilation);
    pack(p, g.values);
    pack(p, g.weights);
    pack(p, g.parameters);
    pack(p, g.bias);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::PrimerReduction &g) {
    pack(p, g.outer);
    pack(p, g.axis_size);
    pack(p, g.inner);
    pack(p, g.values);
    pack(p, g.outputs);
}
inline void pack(std::vector<int> &p, const CudaOperationGeometry::PrimerTriangle &g) {
    pack(p, g.rows);
    pack(p, g.columns);
    pack(p, g.values);
}
inline int kernelId(const std::string &name) {
    if (name == "norm_forward")
        return 0;
    if (name == "norm_backward")
        return 1;
    if (name == "channel_gradient")
        return 2;
    if (name == "resize_forward")
        return 3;
    if (name == "nearest_backward")
        return 4;
    if (name == "bilinear_backward")
        return 5;
    if (name == "causal_mask")
        return 6;
    if (name == "softmax_kernel")
        return 7;
    if (name == "im2col")
        return 8;
    if (name == "col2im")
        return 9;
    if (name == "row_norm_kernel")
        return 10;
    if (name == "row_norm_grad")
        return 11;
    if (name == "projection_kernel")
        return 12;
    if (name == "geglu_kernel")
        return 13;
    if (name == "bicubic_kernel")
        return 14;
    if (name == "pool_kernel")
        return 15;
    if (name == "permute_kernel")
        return 16;
    if (name == "spatial_move")
        return 17;
    if (name == "extended_conv_kernel")
        return 18;
    if (name == "dropout_kernel")
        return 19;
    if (name == "reparameterize_kernel")
        return 20;
    if (name == "batch_norm_kernel")
        return 21;
    if (name == "attention_add_bias")
        return 22;
    if (name == "attention_project")
        return 23;
    if (name == "attention_probabilities")
        return 24;
    if (name == "attention_context")
        return 25;
    if (name == "attention_output")
        return 26;
    if (name == "attention_score_grad")
        return 27;
    if (name == "attention_projected_grad")
        return 28;
    if (name == "attention_weight_grad")
        return 29;
    if (name == "attention_input_grad")
        return 30;
    if (name == "recurrent_kernel")
        return 31;
    if (name == "nms_kernel")
        return 32;
    if (name == "nms_stop_gradient_kernel")
        return 33;
    if (name == "cuda_unary_kernel")
        return 34;
    if (name == "cuda_binary_kernel")
        return 35;
    if (name == "cuda_unary_backward_kernel")
        return 36;
    if (name == "cuda_binary_backward_kernel")
        return 37;
    if (name == "portable_copy")
        return 38;
    if (name == "portable_gemm")
        return 39;
    if (name == "portable_ger")
        return 40;
    if (name == "portable_sequence_constant_forward")
        return 41;
    if (name == "portable_sequence_constant_backward")
        return 42;
    if (name == "pointwise_fusion_forward")
        return 43;
    if (name == "pointwise_fusion_backward")
        return 44;
    if (name == "convolution_nd_forward")
        return 45;
    if (name == "convolution_nd_input_grad")
        return 46;
    if (name == "convolution_nd_weight_grad")
        return 47;
    if (name == "causal_depthwise_forward")
        return 48;
    if (name == "causal_depthwise_input_grad")
        return 49;
    if (name == "causal_depthwise_weight_grad")
        return 50;
    if (name == "swiglu_forward")
        return 51;
    if (name == "swiglu_backward")
        return 52;
    if (name == "primer_unary_forward")
        return 53;
    if (name == "primer_unary_backward")
        return 54;
    if (name == "primer_binary_forward")
        return 55;
    if (name == "primer_binary_backward")
        return 56;
    if (name == "primer_reduce_forward")
        return 57;
    if (name == "primer_reduce_backward")
        return 58;
    if (name == "primer_triangle")
        return 59;
    if (name == "hy_project")
        return 60;
    if (name == "hy_project_dx")
        return 61;
    if (name == "hy_project_dw")
        return 62;
    if (name == "hy_slice")
        return 63;
    if (name == "hy_norm")
        return 64;
    if (name == "hy_norm_dx")
        return 65;
    if (name == "hy_norm_dw")
        return 66;
    if (name == "hy_rope")
        return 67;
    if (name == "hy_gate")
        return 68;
    if (name == "hy_gate_backward")
        return 69;
    if (name == "hy_conv")
        return 70;
    if (name == "hy_silu_backward")
        return 71;
    if (name == "hy_conv_dx")
        return 72;
    if (name == "hy_conv_dw")
        return 73;
    if (name == "hy_prob")
        return 74;
    if (name == "hy_context")
        return 75;
    if (name == "hy_dp")
        return 76;
    if (name == "hy_softmax_backward")
        return 77;
    if (name == "hy_attention_dq")
        return 78;
    if (name == "hy_attention_dkv")
        return 79;
    if (name == "hy_delta")
        return 80;
    if (name == "hy_delta_backward")
        return 81;
    if (name == "hy_delta_reduce_qk")
        return 82;
    if (name == "hy_delta_reduce_ab")
        return 83;
    if (name == "hy_delta_reduce_params")
        return 84;
    if (name == "fusion_norm_statistics")
        return 85;
    if (name == "fusion_attention_project")
        return 86;
    if (name == "fusion_attention_probabilities")
        return 87;
    if (name == "fusion_attention_context")
        return 88;
    return -1;
}
inline std::vector<int> kernelWriteArguments(int id) {
    switch (id) {
    case 0:
        return {5, 6, 7};
    case 1:
        return {7};
    case 2:
        return {5, 6};
    case 3:
        return {4};
    case 4:
        return {4};
    case 5:
        return {4};
    case 6:
        return {3};
    case 7:
        return {5};
    case 8:
        return {4};
    case 9:
        return {4};
    case 10:
        return {6, 7};
    case 11:
        return {5, 6};
    case 12:
        return {7, 8, 9, 10};
    case 13:
        return {5};
    case 14:
        return {5};
    case 15:
        return {5, 6};
    case 16:
        return {4};
    case 17:
        return {4};
    case 18:
        return {6, 7, 8};
    case 19:
        return {5};
    case 20:
        return {7, 8};
    case 21:
        return {7, 8};
    case 22:
        return {3};
    case 23:
        return {5};
    case 24:
        return {5};
    case 25:
        return {5};
    case 26:
        return {6};
    case 27:
        return {6};
    case 28:
        return {8};
    case 29:
        return {10};
    case 30:
        return {7};
    case 31:
        return {3, 4, 5, 6, 7, 8, 9};
    case 32:
        return {6, 7, 8};
    case 33:
        return {3};
    case 34:
        return {4};
    case 35:
        return {5};
    case 36:
        return {5};
    case 37:
        return {6, 7};
    case 38:
        return {4};
    case 39:
        return {5};
    case 40:
        return {5};
    case 41:
        return {5};
    case 42:
        return {5};
    case 43:
        return {5};
    case 44:
        return {6};
    case 45:
        return {5};
    case 46:
        return {5};
    case 47:
        return {5};
    case 48:
        return {5};
    case 49:
        return {5};
    case 50:
        return {5};
    case 51:
        return {5};
    case 52:
        return {6, 7};
    case 53:
        return {4};
    case 54:
        return {5};
    case 55:
        return {5};
    case 56:
        return {6, 7};
    case 57:
        return {4};
    case 58:
        return {5};
    case 59:
        return {4};
    case 60:
        return {5};
    case 61:
        return {5};
    case 62:
        return {5};
    case 63:
        return {4};
    case 64:
        return {5};
    case 65:
        return {6};
    case 66:
        return {5};
    case 67:
        return {4};
    case 68:
        return {5};
    case 69:
        return {6, 7};
    case 70:
        return {5, 6};
    case 71:
        return {5};
    case 72:
        return {5};
    case 73:
        return {5};
    case 74:
        return {5};
    case 75:
        return {5};
    case 76:
        return {5};
    case 77:
        return {5};
    case 78:
        return {5};
    case 79:
        return {7, 8};
    case 80:
        return {10, 11};
    case 81:
        return {12, 13, 14, 15, 16, 17, 18};
    case 82:
        return {5, 6};
    case 83:
        return {5, 6};
    case 84:
        return {5, 6};
    case 85:
        return {4};
    case 86:
        return {4};
    case 87:
        return {4};
    case 88:
        return {4};
    default:
        return {};
    }
}
