module @"smoke" {
  func.func public @"gradient"(%x: tensor<2xf32>, %residual: tuple<>, %seed: tensor<2xf32>) -> tuple<tensor<2xf32>, tensor<2xf32>> {
    %a = stablehlo.multiply %x, %seed : tensor<2xf32>
    %t = "stablehlo.tuple"(%a, %seed) : (tensor<2xf32>, tensor<2xf32>) -> tuple<tensor<2xf32>, tensor<2xf32>>
    return %t : tuple<tensor<2xf32>, tensor<2xf32>>
  }
}
