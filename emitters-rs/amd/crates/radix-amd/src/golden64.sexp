(module
  (stage Virtual)
  (profile "gfx942" (wave Wave64) (sgpr 102 8) (vgpr 256 8) (accum 256 8 (shared-pool 4 4 512)) (special true true true true) (valu-ports 1 1) (valu-constant-bus 1) (tuple-widths 1 2 4 8 16))
  (kernel "kernel"
    (block b0 (params (%0 (reg Scalar 1)) (%1 (lane-mask 2)))
      ((arithmetic Add) (Def %2 (reg Scalar 1)) (Use %0 (reg Scalar 1)))
      ((memory Global Read) (Use %2 (reg Scalar 1)))
      ((wait Loads Global))
      (branch (edge b1 (Use %2 (reg Scalar 1)) (Use %1 (lane-mask 2)))))
    (block b1 (params (%3 (reg Scalar 1)) (%4 (lane-mask 2)))
      (return))
  )
)
