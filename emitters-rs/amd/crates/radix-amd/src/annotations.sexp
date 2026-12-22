(module
  (stage Physical)
  (profile "gfx942" (wave Wave64) (sgpr 102 8) (vgpr 256 8) (accum 256 8 (shared-pool 4 4 512)) (special true true true true) (valu-ports 1 1) (valu-constant-bus 1) (tuple-widths 1 2 4 8 16))
  (kernel "annotations"
    (block b0 (params)
      ((selected "example") (Def (Vector 0 1) (reg Vector 1) (fixed (Vector 0 1)) (tied 1)) (Use (Vector 0 1) (reg Vector 1) (tied 0)) (Use Exec (lane-mask 2) implicit) (Def Vcc (lane-mask 2) implicit) (Def Scc scalar-bool implicit))
      (return))
  )
)
