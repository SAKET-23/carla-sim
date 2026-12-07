# Segmenter gap report

## Frames below 0.4 mIoU: 65 of 500 (18 runs of adjacent scored frames)

| run | frames | min mIoU |
|---|---|---|
| 000478-000484 | 4 (000478, 000480, 000482, 000484) | 0.1231 at 000482 |
| 000524-000562 | 20 (000524, 000526, 000528, 000530, 000532, 000534, ...) | 0.3039 at 000528 |
| 000358-000378 | 11 (000358, 000360, 000362, 000364, 000366, 000368, ...) | 0.3410 at 000378 |
| 000968-000968 | 1 (000968) | 0.3634 at 000968 |
| 000320-000328 | 5 (000320, 000322, 000324, 000326, 000328) | 0.3713 at 000326 |

## Training pixel shares

| class | share |
|---|---|
| road | 36.51 % |
| sidewalk | 5.26 % |
| vehicle | 1.71 % |
| person | 0.04 % |
| static_obstacle | 13.95 % |
| vegetation_terrain | 13.59 % |
| sky | 28.27 % |
| other | 0.67 % |

## Top confusions, approximate confusion (from strips)

- other -> static_obstacle: 64.0 % of other pixels
- person -> static_obstacle: 30.9 % of person pixels
- other -> vegetation_terrain: 20.8 % of other pixels

README claim (road predicted as static_obstacle under the rails): refuted; road -> static_obstacle is 2.7 % of road pixels, the largest road confusion is vehicle (3.9 %).

| class | strips IoU | summary.json IoU |
|---|---|---|
| road | 0.894 | 0.897 |
| sidewalk | 0.620 | 0.612 |
| vehicle | 0.311 | 0.312 |
| person | 0.191 | 0.185 |
| static_obstacle | 0.765 | 0.765 |
| vegetation_terrain | 0.622 | 0.588 |
| sky | 0.790 | 0.773 |
| other | 0.079 | 0.013 |

Check: every class with IoU > 0.1 within 0.05 of summary.json: PASSED
