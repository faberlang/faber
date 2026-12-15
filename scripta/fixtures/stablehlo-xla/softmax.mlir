module {
  func.func public @softmax(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %max_init = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %max = stablehlo.reduce(%arg0 init: %max_init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
    %max_b = stablehlo.broadcast_in_dim %max, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %shift = stablehlo.subtract %arg0, %max_b : tensor<4xf32>
    %exp = stablehlo.exponential %shift : tensor<4xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %sum = stablehlo.reduce(%exp init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
    %sum_b = stablehlo.broadcast_in_dim %sum, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %result = stablehlo.divide %exp, %sum_b : tensor<4xf32>
    return %result : tensor<4xf32>
  }
}
