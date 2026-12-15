module @"smoke" {
  func.func public @"step"(%grid: tensor<5xf32>, %left: tensor<i32>, %right: tensor<i32>) -> tensor<3xf32> {
    %a = "stablehlo.dynamic_slice"(%grid, %left) <{slice_sizes = array<i64: 3>}> : (tensor<5xf32>, tensor<i32>) -> tensor<3xf32>
    %b = "stablehlo.dynamic_slice"(%grid, %right) <{slice_sizes = array<i64: 3>}> : (tensor<5xf32>, tensor<i32>) -> tensor<3xf32>
    %sum = stablehlo.add %a, %b : tensor<3xf32>
    return %sum : tensor<3xf32>
  }
}
