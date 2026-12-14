> Output of `tools/measure_scenes.py --behaviour-only` on the same 14 clips,
> after the camera-motion check and the 48-px floor (4 flags, all false). Only
> the behaviour table is meaningful here; matching figures were not measured.

# Scenes

generated 2026-12-14 12:27 by tools/measure_scenes.py

## Camera and tracker

| scene | size | s | people/frame (med/max) | height med | ≥96 px | eyes med / p90 px | face-capable | id life med / p90 / max s |
|---|---|---|---|---|---|---|---|---|
| 20260909_212845_density_surge_4.mp | 640×360 | 8.3 | 8 / 13 | 113 | 55% | — / — | — | 1.7 / 4.2 / 5.4 |
| 20260909_213231_density_surge_2.mp | 640×360 | 9.9 | 10 / 14 | 102 | 58% | — / — | — | 2.8 / 6.2 / 8.8 |
| 20260909_221909_density_surge_2.mp | 640×360 | 6.3 | 8 / 13 | 88 | 46% | — / — | — | 1.1 / 4.4 / 6.3 |
| 20260909_222158_density_surge_2.mp | 640×360 | 8.6 | 8 / 11 | 77 | 39% | — / — | — | 1.1 / 5.6 / 7.9 |
| Pedestrians_in_Buchanan_Street,_Gl | 1920×1080 | 40.3 | 19 / 27 | 231 | 100% | — / — | — | 1.2 / 10.9 / 24.4 |
| glasgow.mp4 | 1280×720 | 40.3 | 19 / 26 | 156 | 94% | — / — | — | 1.0 / 10.3 / 24.4 |
| shibuya.webm | 1920×1080 | 58.6 | 5 / 19 | 206 | 88% | — / — | — | 0.3 / 2.5 / 7.2 |
| Madavara_metro_station.webm.480p.v | 854×480 | 45.3 | 2 / 7 | 25 | 0% | — / — | — | 0.6 / 3.2 / 13.2 |
| Majerhat_metro_station,_majerhat_r | 854×480 | 23.8 | 1 / 3 | 125 | 61% | — / — | — | 0.3 / 1.1 / 2.4 |
| The_largest_shopping_mall_in_Iran_ | 720×388 | 49.4 | 3 / 14 | 59 | 26% | — / — | — | 0.8 / 1.5 / 2.4 |
| people-detection.mp4 | 768×432 | 49.7 | 2 / 3 | 194 | 99% | — / — | — | 5.1 / 5.5 / 5.8 |
| one-by-one-person-detection.mp4 | 768×432 | 139.4 | 1 / 1 | 378 | 100% | — / — | — | 13.4 / 23.9 / 27.0 |
| store-aisle-detection.mp4 | 720×404 | 65.4 | 4 / 6 | 203 | 97% | — / — | — | 9.0 / 42.6 / 49.6 |
| face-demographics-walking.mp4 | 768×432 | 61.0 | 1 / 3 | 272 | 100% | — / — | — | 6.4 / 7.2 / 7.3 |

## Separation (d') — per crop and per half-second burst

| scene | crop: clothing / wb / ReID | burst: clothing / wb / ReID / fused | burst pairs gen / imp |
|---|---|---|---|
| 20260909_212845_density_surge_4.mp | — / — / — | — / — / — / — | 0 / 0 |
| 20260909_213231_density_surge_2.mp | — / — / — | — / — / — / — | 0 / 0 |
| 20260909_221909_density_surge_2.mp | — / — / — | — / — / — / — | 0 / 0 |
| 20260909_222158_density_surge_2.mp | — / — / — | — / — / — / — | 0 / 0 |
| Pedestrians_in_Buchanan_Street,_Gl | — / — / — | — / — / — / — | 0 / 0 |
| glasgow.mp4 | — / — / — | — / — / — / — | 0 / 0 |
| shibuya.webm | — / — / — | — / — / — / — | 0 / 0 |
| Madavara_metro_station.webm.480p.v | — / — / — | — / — / — / — | 0 / 0 |
| Majerhat_metro_station,_majerhat_r | — / — / — | — / — / — / — | 0 / 0 |
| The_largest_shopping_mall_in_Iran_ | — / — / — | — / — / — / — | 0 / 0 |
| people-detection.mp4 | — / — / — | — / — / — / — | 0 / 0 |
| one-by-one-person-detection.mp4 | — / — / — | — / — / — / — | 0 / 0 |
| store-aisle-detection.mp4 | — / — / — | — / — / — / — | 0 / 0 |
| face-demographics-walking.mp4 | — / — / — | — / — / — / — | 0 / 0 |

## Do the shipped thresholds transfer? Stranger bursts over them

Built-in thresholds were set to 1% on the promenade.

| scene | clothing | wb | ReID | fused |
|---|---|---|---|---|
| 20260909_212845_density_surge_4.mp | — | — | — | — |
| 20260909_213231_density_surge_2.mp | — | — | — | — |
| 20260909_221909_density_surge_2.mp | — | — | — | — |
| 20260909_222158_density_surge_2.mp | — | — | — | — |
| Pedestrians_in_Buchanan_Street,_Gl | — | — | — | — |
| glasgow.mp4 | — | — | — | — |
| shibuya.webm | — | — | — | — |
| Madavara_metro_station.webm.480p.v | — | — | — | — |
| Majerhat_metro_station,_majerhat_r | — | — | — | — |
| The_largest_shopping_mall_in_Iran_ | — | — | — | — |
| people-detection.mp4 | — | — | — | — |
| one-by-one-person-detection.mp4 | — | — | — | — |
| store-aisle-detection.mp4 | — | — | — | — |
| face-demographics-walking.mp4 | — | — | — | — |

## Same person still over the shipped threshold, by time apart (ReID / wb)

| scene | 0.5–1 s | 1–2 s | 2–4 s | 4–10 s |
|---|---|---|---|---|
| 20260909_212845_density_surge_4.mp | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| 20260909_213231_density_surge_2.mp | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| 20260909_221909_density_surge_2.mp | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| 20260909_222158_density_surge_2.mp | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| Pedestrians_in_Buchanan_Street,_Gl | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| glasgow.mp4 | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| shibuya.webm | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| Madavara_metro_station.webm.480p.v | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| Majerhat_metro_station,_majerhat_r | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| The_largest_shopping_mall_in_Iran_ | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| people-detection.mp4 | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| one-by-one-person-detection.mp4 | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| store-aisle-detection.mp4 | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |
| face-demographics-walking.mp4 | — / — (n 0) | — / — (n 0) | — / — (n 0) | — / — (n 0) |

## Search — the real person in the top 5 / top 10 (chance in brackets)

| scene | method | 0.5–1 s | 1–2 s | 2–4 s | 4–10 s |
|---|---|---|---|---|---|
| 20260909_212845_density_surge_4.mp | — | — | — | — | — |
| 20260909_213231_density_surge_2.mp | — | — | — | — | — |
| 20260909_221909_density_surge_2.mp | — | — | — | — | — |
| 20260909_222158_density_surge_2.mp | — | — | — | — | — |
| Pedestrians_in_Buchanan_Street,_Gl | — | — | — | — | — |
| glasgow.mp4 | — | — | — | — | — |
| shibuya.webm | — | — | — | — | — |
| Madavara_metro_station.webm.480p.v | — | — | — | — | — |
| Majerhat_metro_station,_majerhat_r | — | — | — | — | — |
| The_largest_shopping_mall_in_Iran_ | — | — | — | — | — |
| people-detection.mp4 | — | — | — | — | — |
| one-by-one-person-detection.mp4 | — | — | — | — | — |
| store-aisle-detection.mp4 | — | — | — | — | — |
| face-demographics-walking.mp4 | — | — | — | — | — |

## Behaviour flags raised (nothing staged happened in any clip)

| scene | running | fall | loitering | ids living ≥ 60 s | view moving (flags paused) |
|---|---|---|---|---|---|
| 20260909_212845_density_surge_4.mp | 0 | 0 | 0 | 0% | 0% |
| 20260909_213231_density_surge_2.mp | 0 | 0 | 0 | 0% | 0% |
| 20260909_221909_density_surge_2.mp | 0 | 0 | 0 | 0% | 0% |
| 20260909_222158_density_surge_2.mp | 0 | 0 | 0 | 0% | 0% |
| Pedestrians_in_Buchanan_Street,_Gl | 1 | 0 | 0 | 0% | 4% |
| glasgow.mp4 | 1 | 0 | 0 | 0% | 4% |
| shibuya.webm | 2 | 0 | 0 | 0% | 31% |
| Madavara_metro_station.webm.480p.v | 0 | 0 | 0 | 0% | 14% |
| Majerhat_metro_station,_majerhat_r | 0 | 0 | 0 | 0% | 100% |
| The_largest_shopping_mall_in_Iran_ | 0 | 0 | 0 | 0% | 45% |
| people-detection.mp4 | 0 | 0 | 0 | 0% | 0% |
| one-by-one-person-detection.mp4 | 0 | 0 | 0 | 0% | 0% |
| store-aisle-detection.mp4 | 0 | 0 | 0 | 0% | 0% |
| face-demographics-walking.mp4 | 0 | 0 | 0 | 0% | 0% |

Footage: 606 s across 14 clips; 4 flags in total.