(module
  (stage Virtual)
  (profile "gfx942" (wave Wave64) (sgpr 102 8) (vgpr 256 8) (accum 256 8 (shared-pool 4 4 512)) (special true true true true) (valu-ports 1 1) (valu-constant-bus 1) (tuple-widths 1 2 4 8 16))
  (kernel "allocate"
    (block b0 (params ((Scalar 7 1) (reg Scalar 1)) (%0 (reg Vector 2)))
      ((selected "quad") (Def %1 (reg Scalar 4)))
      ((selected "accum") (Def %2 (reg Accum 4)))
      ((selected "consume") (Use %0 (reg Vector 2)) (Use %1 (reg Scalar 4)) (Use %2 (reg Accum 4)))
      (return))
  )
)
