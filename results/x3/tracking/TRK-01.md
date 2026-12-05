# TRK-01: Jacobians and CTRV limit

Data: (a) random states

Pass bar: Jacobian error < 1e-6; CTRV limit continuous

Verdict: **pass**

| Check | Measured | Pass bar | Outcome |
|---|---|---|---|
| max Jacobian error cv | 3.2920236364163554e-09 | < 1e-6 | PASSED |
| max Jacobian error ca | 3.369026991862828e-09 | < 1e-6 | PASSED |
| max Jacobian error ctrv | 3.4179876048507717e-09 | < 1e-6 | PASSED |
| max Jacobian error radar | 1.5583245804862145e-09 | < 1e-6 | PASSED |
| CTRV limit psi_dot -> 0 equals CV (max abs diff, w in 1e-9..1.1e-6) | 1.099999997755674e-07 | < 1e-6 | PASSED |
