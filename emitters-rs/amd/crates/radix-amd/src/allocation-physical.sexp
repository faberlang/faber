(module
  (stage Physical)
  (profile "gfx942" (wave Wave64) (sgpr 102 8) (vgpr 256 8) (accum 256 8 (shared-pool 4 4 512)) (special true true true true) (valu-ports 1 1) (valu-constant-bus 1) (tuple-widths 1 2 4 8 16))
  (kernel "allocate"
    (block b0 (params ((Scalar 7 1) (reg Scalar 1)) ((Vector 0 2) (reg Vector 2)))
      ((selected "quad") (Def (Scalar 0 4) (reg Scalar 4)))
      ((selected "accum") (Def (Accum 0 4) (reg Accum 4)))
      ((selected "consume") (Use (Vector 0 2) (reg Vector 2)) (Use (Scalar 0 4) (reg Scalar 4)) (Use (Accum 0 4) (reg Accum 4)))
      (return))
  )
)
