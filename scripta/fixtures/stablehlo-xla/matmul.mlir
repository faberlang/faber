module @"smoke" {
  func.func public @"dense"(%v0: tensor<2x2xf32>, %v1: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %v2 = "stablehlo.dot_general"(%v0, %v1) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    return %v2 : tensor<2x2xf32>
  }
}
