(module
  (stage Virtual)
  (profile "synthetic-wave32" (wave Wave32) (sgpr 102 8) (vgpr 256 8) (accum none) (special true true true true) (valu-ports 1 1) (valu-constant-bus 1) (tuple-widths 1 2 4 8 16))
  (kernel "loop"
    (block b0 (params (%0 (lane-mask 1)))
      (branch (edge b1 (Use %0 (lane-mask 1)))))
    (block b1 (params (%1 (lane-mask 1)))
      (branch-exec-zero (edge b2) (edge b1 (Use %1 (lane-mask 1)))))
    (block b2 (params)
      (return))
  )
)
