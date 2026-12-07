# Evidence seg: confusion after the ego mask (Town10HD, highway; model final_seg, no retraining)

Data: `evidence_seg_confusion.json` (per camera, GT rows x prediction cols, ego-body pixels excluded).

- Town10HD false positives are road -> static_obstacle (cam_F 35% of road pixels, cam_R 71%, cam_RL up to 22% of all pixels),
  then road -> sidewalk (9-11%) and road -> vehicle (cam_F 10% of road). Vegetation on road is 0.1-0.3%: not the issue.
  Road IoU is 0.45 (F) and 0.15 (R); the model fails to recognise Town10HD asphalt, a domain gap, not preprocessing.
- Highway: no large FP pair (largest are 1-2% of pixels: road -> sidewalk 6.9% of road in cam_R). The rear-cam drop is
  not the ego body (the mask lifts R from 0.50 to 0.52): cam_R road IoU 0.86 vs 0.98 in cam_F, and the nanmean over
  classes is dragged by near-empty classes (vehicle, sidewalk, other score ~0 in every cam).
- Cheap preprocessing check (12 Town10HD ticks, cam_F / cam_R mIoU): native 448x800 0.381 / 0.352 (used); BGR swap 0.232 / 0.193;
  720x1280 (config default) 0.304 / 0.302; 360x640 0.302 / 0.303. Native is best, so no camera-model fix; not implemented.
