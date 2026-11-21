---
license: cc0-1.0
pretty_name: Xenarch
tags: [moon, mars, lroc, hirise, planetary-science, anomaly-detection, technosignatures, object-detection, image-classification]
size_categories: [10K<n<100K]
configs:
  - config_name: terrain_moon
    data_dir: natural-terrain_training/moon_lroc-nac
  - config_name: terrain_mars
    data_dir: natural-terrain_training/mars_hirise
  - config_name: terrain_moon_ohrc
    data_dir: natural-terrain_training/moon_chandrayaan2-ohrc
  - config_name: terrain_legacy
    data_dir: natural-terrain_training/legacy_mixed-cameras
  - config_name: terrain_moon_fixed_scale
    data_dir: natural-terrain_training/fixed-scale/moon_1.0m-px_lroc-nac-ohrc
  - config_name: terrain_mars_fixed_scale
    data_dir: natural-terrain_training/fixed-scale/mars_0.5m-px_hirise
  - config_name: classifier_moon_scale
    data_dir: classifier-set_hardware-vs-natural/chips_moon-scale_1.0m-px
  - config_name: classifier_mars_scale
    data_dir: classifier-set_hardware-vs-natural/chips_mars-scale_0.5m-px
  - config_name: classifier
    data_files: classifier-set_hardware-vs-natural/classifier_moon-mars-earth_lroc-nac-ohrc-hirise-naip.csv
  - config_name: fpr_pool
    data_files: natural-terrain_fpr-pool_lroc-nac_hirise/chips_fpr-pool_lroc-nac_hirise.csv
  - config_name: artifact_images
    data_dir: human-hardware_ground-truth/crops_lroc-nac_hirise
    default: true
  - config_name: trace_labels
    data_dir: human-traces_labels/chips_lroc-nac_hirise
  - config_name: labels
    data_files: human-traces_labels/labels_moon-mars_lroc-nac_hirise.csv
  - config_name: synthetic_injections
    data_dir: synthetic-injections_lroc-nac_hirise/injected_lroc-nac_hirise
  - config_name: synthetic_injections_natural
    data_dir: synthetic-injections_lroc-nac_hirise/natural_lroc-nac_hirise
  - config_name: injections
    data_files: synthetic-injections_lroc-nac_hirise/injections_moon-mars_lroc-nac_hirise.csv
  - config_name: catalog
    data_files: human-hardware_ground-truth/catalog_moon-mars_lroc-nac_hirise.csv
  - config_name: sites
    data_files: human-hardware_ground-truth/derived/sites_moon-mars.csv
  - config_name: frames
    data_files: human-hardware_ground-truth/derived/frames_lroc-nac_hirise.csv
  - config_name: rover_frames
    data_files: human-hardware_ground-truth/derived/rover-frames_mars_hirise.csv
---
# Xenarch

Data for Xenarch, an unsupervised anomaly detector for planetary imagery. The model sees only natural
terrain (`natural-terrain_training/`); the places where it *should* raise a flag are the known human-made hardware on the
Moon and Mars: landers, rovers, experiment packages, crash and rocket-stage impact craters (`human-hardware_ground-truth/`).
Keep the two apart: `natural-terrain_training/` is training data, `human-hardware_ground-truth/` is the test.
`human-traces_labels/` turns that ground truth into a labelled classification set: every trace humans left (landers,
rovers, rover tracks, astronaut footpaths, experiments, impact craters, landing hardware, blast zones) as a chip with
its class, plus natural-terrain chips of the same sites before arrival. `synthetic-injections_lroc-nac_hirise/` is
synthetic test data: natural terrain with one rendered or pasted hardware object, to measure how often a detector
finds an object of a given size, sun angle and terrain (never use it as real ground truth or for training Xenarch).
`classifier-set_hardware-vs-natural/` puts all of it together for a supervised hardware-vs-natural classifier: real and
synthetic hardware against natural lunar, Martian and Earth terrain, every chip at one ground scale per body (Moon
1.0 m/px, Mars 0.5 m/px; the same scale as `natural-terrain_training/fixed-scale/`). `natural-terrain_fpr-pool_lroc-nac_hirise/`
is natural terrain picked blindly from frames used nowhere else, kept aside to measure false-positive rates: never train on it.

Every folder and file name says what it holds and which camera took it (`lroc-nac` = LRO Narrow Angle
Camera, Moon; `hirise` = MRO HiRISE, Mars; `chandrayaan2-ohrc` = Chandrayaan-2 OHRC, Moon; `naip` = USDA NAIP aerial
photos, Earth), so a folder copied out of the dataset still explains itself.

```
natural-terrain_training/                      natural terrain, no hardware (training + validation)
  moon_lroc-nac/
    metadata.csv
    moon_<landform>_lroc-nac/*.png             445 LROC NAC tiles, 1024×1024, 0.4–1.8 m/px
  mars_hirise/
    metadata.csv
    mars_<landform>_hirise/*.png               384 HiRISE tiles, 1024×512, ~0.5 m/px
  moon_chandrayaan2-ohrc/
    metadata.csv
    moon_cratered_highlands_chandrayaan2-ohrc/*.png
                                               300 Chandrayaan-2 OHRC tiles, 1024×1024, 0.23-0.26 m/px: the
                                               sharpest lunar orbital imagery (three calibrated scenes, 62-74 S)
  legacy_mixed-cameras/                        the original mixed set (formerly xenarch-imagery)
    metadata.csv
    <body>_<camera>/*.png                      984 full images: moon_clementine, moon_lroc-nac-wac,
                                               moon_chandrayaan2-tmc2, mars_ctx, mars_hirise
  fixed-scale/                                 the same terrain at ONE scale per body (same split)
    moon_1.0m-px_lroc-nac-ohrc/
      metadata.csv
      moon_<landform>_lroc-nac/*.png           356 LROC NAC tiles resampled whole to 1.0 m/px (410-1126 px a side)
      moon_cratered_highlands_chandrayaan2-ohrc/*.png   149 OHRC tiles of 1024×1024 at 1.0 m/px (1 km each)
    mars_0.5m-px_hirise/
      metadata.csv
      mars_<landform>_hirise/*.png             384 HiRISE tiles, already 0.5 m/px (unchanged)
natural-terrain_fpr-pool_lroc-nac_hirise/      UNLABELLED natural terrain for false-positive rates (split = test, never train)
  tiles_fpr-pool_lroc-nac_hirise.csv           one row per tile; chips_fpr-pool_lroc-nac_hirise.csv one row per chip
                                               Moon: 289 LROC NAC tiles from 150 frames -> 2,619 chips (171.6 km²)
                                               Mars: 300 HiRISE tiles from 150 observations -> 2,400 chips (39.3 km²)
  tiles_lroc-nac_hirise/<body>_<camera>/*.png  native resolution, the training sets' stretch
  chips_moon-1.0m-px_mars-0.5m-px/<body>_<camera>/*.png   every 256×256 cell at the body's fixed scale
  contact-sheet_fpr-pool_lroc-nac_hirise.jpg
classifier-set_hardware-vs-natural/            256×256 chips, hardware vs natural, Moon at 1.0 m/px and Mars at 0.5 m/px
  classifier_moon-mars-earth_lroc-nac-ohrc-hirise-naip.csv   THE table: one row per chip (`target`, `label`, `source`)
  chips_moon-scale_1.0m-px/<label>/<source>_<name>.png       (+ metadata.csv)
  chips_mars-scale_0.5m-px/<label>/<source>_<name>.png
  earth-hard-negatives_naip.csv                the Earth sites (NAIP), with the sun at noon
  contact-sheets/                              one per scale and label, overview.jpg, earth-hard-negatives_naip.jpg
human-hardware_ground-truth/                   known human-made objects (ground truth)
  catalog_moon-mars_lroc-nac_hirise.csv        THE table: 4,633 rows, one per object × orbital frame (100 objects)
  boxes-coco_lroc-nac_hirise.json              bounding boxes around the hardware in the crops (COCO); crops where
                                               the hardware could not be identified carry `unboxed_reason`
  crops_lroc-nac_hirise/                       527 crops of 2048×2048 around 95 objects
    metadata.csv
    moon_lroc-nac/<site>_lroc-nac/<frame>_<site>.png
    mars_hirise/<site>_hirise/<frame>_<site>.png
  derived/                                     views of the catalog, rebuilt with it
    sites_moon-mars.csv                        100 objects: coordinates and their source, arrival, best frame
    frames_lroc-nac_hirise.csv                 every orbital frame covering each object
    rover-frames_mars_hirise.csv               HiRISE frames that caught Curiosity / Perseverance where they were that sol
human-traces_labels/                         every labelled human trace as a 256×256 chip, by class
  labels_moon-mars_lroc-nac_hirise.csv         THE label table: one row per chip, `label` = class
  chips_lroc-nac_hirise/
    metadata.csv
    moon_lroc-nac/moon_<class>_lroc-nac/<object>_<frame>.png
    mars_hirise/mars_<class>_hirise/<object>_<frame>.png
  contact-sheets_lroc-nac_hirise/              one preview sheet per class (box outlined) + overview
synthetic-injections_lroc-nac_hirise/        SYNTHETIC test data: natural terrain + one injected hardware object
  injections_moon-mars_lroc-nac_hirise.csv     THE table: one row per injected image (what was injected, where, how)
  boxes-coco_synthetic_lroc-nac_hirise.json    the same annotations for the whole set in one COCO file
  realism-report_lroc-nac_hirise.csv           every rendered design against every real frame of that hardware
  natural_lroc-nac_hirise/                     the natural terrain alone, by what it shows
    metadata.csv
    moon_lroc-nac/moon_<landform>_lroc-nac/moon_<landform>_natural_<n>.png
    mars_hirise/mars_<landform>_hirise/mars_<landform>_natural_<n>.png
  injected_lroc-nac_hirise/                    1,431 images of 512×512: the same terrain with the object, by what was added
    metadata.csv
    moon_lroc-nac/moon_<class>_lroc-nac/moon_<kind>_<object>_<n>.png     kind: rendered, real-sprite
    mars_hirise/mars_<class>_hirise/mars_<kind>_<object>_<n>.png
  masks_lroc-nac_hirise/                       pixel masks, same sub-paths as injected: 1 object, 2 its cast shadow, 3 context
  annotation-synthetic-injection_lroc-nac_hirise/   one COCO file per image, same sub-paths as injected
  contact-sheets_lroc-nac_hirise/              real-vs-model (start here), zoomed galleries, designs, clean | injected pairs per body and kind
raw/legacy_source-files/                       what the legacy set was made from (not needed for training)
  <body>_<camera>_originals/                   Clementine JPEGs, HiRISE .IMG EDRs as downloaded
  <body>_<camera>_pds-labels/                  one PDS label (JSON / XML) per image, summarised in the legacy metadata.csv
  squares_mixed-cameras/                       1,240 fixed-size chips cut by the first pipeline
  manifest.csv                                 download log of the first pipeline
```

All images are 8-bit grayscale PNG, each stretched from its 0.5–99.5 percentile (native OHRC tiles: calibrated 8-bit
values, no stretch). The terrain sets, crops, label chips and injections are at native resolution (only label chips of boxes larger
than ~190 px are resized, `chip_scale` > 1). `fixed-scale/`, `classifier-set_hardware-vs-natural/` and the pool's chips
are resampled to one scale per body: Moon 1.0 m/px, Mars 0.5 m/px. Sources are only reduced, or enlarged by at most 10 %
(a source coarser than 1.1 m/px on the Moon or 0.55 m/px on Mars is left out); Lanczos on floating-point values (its
kernel widens with the reduction, so it averages like a coarser pixel), rounded back to 8 bit, no new stretch.
`resample_factor` = source m/px ÷ chip m/px (< 1: reduced). Scripts that build every file live in the Project Prometheus repository
(`xenarch_lroc_nac_dataset.py`, `xenarch_hirise_dataset.py`, `artifact-site-catalog/`; `xenarch_hf.py` publishes
them under these names).

## Columns

The same name means the same thing in every table:

| Column | Meaning |
|---|---|
| `file_name` | image path relative to the folder of the table (crops: relative to `crops_lroc-nac_hirise/`) |
| `split` | `train` or `validation`; fixed per source frame (a hash of `frame_id`, ~10% validation), so tiles of one frame never straddle the split |
| `body`, `instrument` | `Moon` / `Mars`; `LROC NAC`, `HiRISE RED`, … |
| `landform` | terrain class, = the folder name's middle part |
| `frame_id` | archive product (LROC `M…LC`) or observation (HiRISE `ESP_…`) the image was cut from |
| `lat`, `lon_east` | degrees, planetocentric, east-positive 0–360 |
| `incidence_deg` | sun angle from vertical (0° = sun overhead; 90° = sun at the horizon) |
| `emission_deg`, `phase_deg` | viewing angle from vertical; sun–surface–camera angle |
| `resolution_m_px` | metres per pixel |
| `utc_start`, `solar_longitude_ls` | acquisition time; Mars season (Ls) |

## natural-terrain_training/

**moon_lroc-nac** (LROC NAC CDR, calibrated): six landform folders, `moon_fresh_craters_lroc-nac`,
`moon_mass_wasting_lroc-nac`, `moon_tectonic_lroc-nac`, `moon_volcanic_lroc-nac`, `moon_chains_terrain_lroc-nac`,
`moon_polar_lroc-nac`. Targets come from the IAU gazetteer; each was imaged under several
sun angles; tile 0 is centred on the target and tiles 1–3 are its neighbours across the strip, so `lat`, `lon_east`
are the target's coordinates (`target` is its name). Anything within 10 km of a landing or impact site was skipped.
Also `line0`, `sample0` (tile origin in the source image) and `source_url`.

**mars_hirise** (HiRISE EDR, raw bin-2 RED channels, odd columns repaired): six landform folders,
`mars_aeolian_hirise`, `mars_slopes_hirise`, `mars_periglacial_ice_hirise`, `mars_polar_hirise`, `mars_impacts_hirise`,
`mars_layers_volcanic_hirise`, chosen from the HiRISE team's own rationale per observation (`rationale`) and spread
over sun angles. File names end with the `sub_landform` (dunes, gullies, …). `lat`, `lon_east` are the observation
centre; `channel` is the CCD channel. Observations mentioning hardware or within 15 km of a lander, rover or crash
site were skipped.

**moon_chandrayaan2-ohrc** (calibrated OHRC scenes mirrored on the Internet Archive): one landform folder, three scenes
of cratered southern highlands (62-74 S). The OHRC label gives no sun angles: `incidence_deg` is computed from the scene
time and the tile centre (Meeus' selenographic position of the Sun, checked against ODE's incidence on the 445 LROC NAC
tiles: median error 0.07°, 90th percentile 0.33°); `emission_deg` and `phase_deg` stay empty.

None of these sets has been checked tile by tile for hardware.

**fixed-scale/** holds the same natural terrain at one scale per body (see above), so object size in pixels is the same
in every image: LROC NAC tiles resampled whole to 1.0 m/px (89 tiles coarser than 1.1 m/px left out), new 1 km OHRC
tiles cut from the three scenes, stretched like the others and reduced ~4× (the 0.25 m/px tiles would shrink to
~250 px), HiRISE unchanged.
`split`, `frame_id` and the angles are those of the source; `source_resolution_m_px`, `resample_factor`, `source_file`,
`source_x0`, `source_y0`, `source_side_px` say where each tile came from.

**legacy_mixed-cameras** is the first-phase training set, formerly `xenarch-imagery`, one folder per body and camera.
Mixed bodies, instruments and resolutions (Clementine ~100–200 m/px, CTX ~6 m/px, HiRISE bin 1–4), no landform labels,
no hardware exclusion. `metadata.csv` is summarised from the PDS labels in `raw/`: empty where the archive marks a value
missing (most Clementine angles); HiRISE position, angles and time come from the HiRISE RDR index, its resolution is
nominal (0.25 m × binning). Mk15 trains on it; prefer `moon_lroc-nac/` and `mars_hirise/` for new work.

## human-hardware_ground-truth/

**catalog_moon-mars_lroc-nac_hirise.csv** is the primary table: one row per object per orbital frame that contains it,
with the object (id, name, type, mission, coordinates and their uncertainty, arrival date), the frame (sun and viewing
angles, resolution, `usable`, `after_arrival`, archive URLs), the crop cut from it (`crop_file` relative to
`crops_lroc-nac_hirise/`, `crop_x`, `crop_y`) and its box if any. Frames taken before the object arrived are kept
(`after_arrival` = False): the "before" half of before/after pairs. `usable` = after arrival, sunlit (incidence < 90°)
and resolution ≤ 2 m/px.

Objects (78 Moon, 22 Mars; positions from the LROC team's anthropogenic-objects table, 2026-08-14, unless noted):

- Moon, landed: Apollo 11–17 LMs, ALSEPs, seismometers, retroreflectors, LRVs, Apollo 17 SEP; Surveyor 1/3/5/6/7;
  Luna 16/17/20/21/23/24, Lunokhod 1/2; Chang'e 3/4/5/6, Yutu, Yutu-2; Chandrayaan-3 Vikram and Pragyan; SLIM;
  IM-1 Odysseus, IM-2 Athena; Blue Ghost 1.
- Moon, impacts: Apollo 13–17 S-IVB stages, Apollo 12 LM ascent stage, Surveyor 3/5/6 retrorockets, Ranger 6–9,
  LCROSS Centaur (permanent shadow: no NAC frame shows it), GRAIL Ebb and Flow, LADEE, Beresheet, Longjiang-2,
  Chandrayaan-2 Vikram, Hakuto-R 1 and 2, Luna 25, the 2022 rocket-body double crater, the 2026 Falcon 9 upper stage
  (no archived frame after the impact yet).
- Moon, candidate positions only (`object` says so): Apollo 14 LM ascent stage, SMART-1, Chang'e 1, two rival
  Luna 9 sites ~28 km apart. Yutu-2's position is in the Chinese mission frame (±450 m).
- Mars: Phoenix; Curiosity and Perseverance (landing site and rover per sol); Perseverance heat shield, backshell,
  descent stage and Ingenuity; InSight with heat shield and backshell; Viking 1/2, Pathfinder (radio tracking,
  ±300 m); Spirit and Opportunity final positions; Beagle 2; Tianwen-1 lander. Schiaparelli, Zhurong and the Mars 3
  candidate have only the centre of a HiRISE image aimed at them (±1–3 km).

Not in the catalog (no published position): Luna 13; Apollo 15/17 LM ascent stages; Kaguya, Chandrayaan-1 MIP,
Lunar Prospector; Chang'e 5/6 ascenders; Curiosity's and Phoenix's heat shields and backshells; Schiaparelli's and
Tianwen-1's parachutes and shields; Spirit's and Opportunity's landing hardware.

**crops_lroc-nac_hirise/**: 2048² crops around each object, `label` = `artifact` or `before_arrival` (same ground before the
object arrived). Moon crops are in raw NAC geometry, Mars crops are map-projected. `obj_x`, `obj_y` is the
catalog's nominal pixel, not the measured one: use the boxes file for that. Objects added to the catalog later may have
no crop yet (empty `crop_file`).

**boxes-coco_lroc-nac_hirise.json**: COCO file. `images` lists every crop (`file_name` relative to `crops_lroc-nac_hirise/`,
plus frame metadata); `annotations` holds one `bbox` `[x, y, w, h]` per object per crop, pixels in the 2048² crop, origin
top-left; `categories` has one entry per object (`name` = `site_id` of the catalog). Tracks are categories of their own
(`<mission>_footpaths`, `<rover>_tracks`, not in the catalog) with one box per visible segment. Boxes include the object's shadow. `confidence` is `high` (unambiguous: bright body with hard
shadow, tracks, or matches a published labeled image), `medium` (right size and shadow at the predicted position) or
`low` (could be a rock). `note` says how the box was found. All six Apollo sites are boxed; most small Soviet and
Chinese landers and most Mars rover frames are not (their image record's `unboxed_reason` says why).

**derived/** holds views of the same data, rebuilt with the catalog; edit nothing there by hand.
`sites_moon-mars.csv` (one row per object, with the source of its coordinates), `frames_lroc-nac_hirise.csv` (every
frame per object; `obj_sample_frac` / `obj_line_frac` give the object's position in a raw NAC frame **only
approximately**, off by up to ~1,300 px), `rover-frames_mars_hirise.csv` (`object_lat`, `object_lon_east`: where the
rover was on that sol, from NASA/JPL waypoints).

## human-traces_labels/

One 256×256 chip per labelled trace, cut from the 2048² crops around each box of the COCO file (boxes larger than
~190 px are cut wider and resized, see `chip_scale`). The same object seen at the same spot through two crops of one
frame gives one chip. Classes (`label`, = the folder name's middle part):

| Class | What |
|---|---|
| `lander` | crewed and robotic landers, Moon and Mars |
| `rover` | rovers and the Apollo LRVs |
| `rover-tracks` | wheel tracks (Apollo 15/16/17 LRV, Curiosity) |
| `astronaut-footpaths` | trails of footprints (Apollo 12/14/16/17). Single footprints (~0.3 m) are below the resolution of every camera here |
| `surface-experiment` | ALSEP, seismometers, laser retroreflectors, Apollo 17 SEP |
| `impact-crater` | crash, rocket-stage, ascent-stage and retrorocket impact craters |
| `landing-hardware` | heat shields, backshells with parachutes, the Perseverance descent stage |
| `landing-blast-zone` | ground scoured by descent engines (Curiosity, Perseverance) |
| `natural-terrain` | negatives: the same sites in frames taken before arrival (centre + four quadrants of each crop) |

Columns besides the common ones: `object_id` (catalog `site_id`, or the track category), `object`, `object_type`
(catalog type), `mission`, `location_id` (objects within 10 km share one), `crop_file` (the source crop, path in this
dataset), `chip_x0`, `chip_y0`, `chip_side_px` (where the chip sits in the crop, crop pixels), `chip_scale` (crop px per
chip px), `box_x_min` … `box_y_max` (the labelled box in chip pixels; empty for natural terrain), `box_confidence`,
`includes_shadow`, `note` (how the box was found), `source_url`. `resolution_m_px` is the chip's own pixel scale.
`split` is fixed per location, so no terrain is in both halves: the hash split of the other tables, plus one validation
location for every class seen in two or more locations. Tracks are few (one to three segments per site where they are
unmistakable); treat `medium` boxes as likely, not certain.

## synthetic-injections_lroc-nac_hirise/

Injection-recovery test set, built by `xenarch_inject.py`. Every row of the table is a pair of 512×512 images:
`natural_file`, a crop of a natural-terrain tile (`background_file`, a path in this dataset), filed by body and landform; and
`file_name`, the same crop with one object added, filed by body and object class. The two end in the same number. The natural
image has the same `gain`, `gamma` and resampling as its injected twin, so the only difference between them is the object.
`mask_file` marks the object (1), its cast shadow (2) and everything else that changed (3: blast zone, tracks, ejecta, faint fringe); no pixel outside the mask differs by more than 2 DN. `annotation_file` is a complete COCO file for that image:
category, `bbox` of the object with its shadow in pixels `[x, y, w, h]`, `bbox_object_only`, `segmentation` polygons, plus the
object's name and size. Category ids are the same in every file and in `boxes-coco_synthetic_lroc-nac_hirise.json`. Two kinds:

| `kind` | What | Images |
|---|---|---|
| `rendered` | past and new hardware built from parts at real dimensions (raised bodies, tapering upper structures, masts, panels, wheels), lit by the tile's own sun | 949 |
| `real-sprite` | real hardware cut out of the LROC / HiRISE crops (high-confidence boxes): its bright body and the shadow touching it, without the halo, turned by its own body-to-shadow direction onto the tile's sun, only shrunk, only into tiles whose sun incidence is within 12° of the source frame's | 482 |

Rendered designs (`hardware_id`, `era`): Moon past: Apollo LM descent stage, Surveyor, Luna 16-24, Lunokhod, Apollo
LRV, Chang'e 3/4 lander, Yutu, a spacecraft impact crater; Moon new: Nova-C, Blue Ghost, Blue Moon MK1, Starship HLS,
a surface habitat, the Lunar Terrain Vehicle, a vertical solar array, a fission power unit; Mars past: Viking,
Pathfinder, Phoenix / InSight, Spirit / Opportunity, Curiosity / Perseverance, a heat shield, a backshell with its
parachute; Mars new: a habitat dome, the Sample Retrieval Lander, a pressurised rover.

The renderer is calibrated on the real hardware: `realism-report_lroc-nac_hirise.csv` and
`contact-sheets_lroc-nac_hirise/real-vs-model_lroc-nac_hirise.jpg` compare every design with every real frame of that hardware at
the same sun and m/px, measured by the same code. The tiles are stretched 8-bit, so one unit of ground radiance is far more than
the DN of the ground (`radiance_scale_dn`, estimated from the tile's contrast and sun); composited in radiance, then blurred, then
clipped, with bright parts rolling off instead of turning into flat white shapes (`body_contrast_dn`). Shadows are swept from each part at its
own height, so they taper and detach, and bend over the terrain (relief from the tile's shading); their edge width is tuned on real
hardware and natural shadows, and they are as dark as the natural shadows of their own terrain (`shadow_soft_px`, `shadow_floor_dn`). Rendered objects are softer than real hardware (no saturated bodies, lighter shadows, shorter shadows), so recall measured on them is a cautious figure. Heights match the real shadows (Apollo LM: 3.5 m).
Objects stand on flat-ish lit ground, not on crater walls or in shadow.

What varies, all in the table: object size (`scale_factor` 0.92–1.08: hardware has fixed dimensions; impact craters 10–35 m,
`width_m`), resolution (`resolution_m_px`: the tile's own, and on the Moon a coarser camera, `camera_downscale` 1.5 or 2), sun
(`incidence_deg`, `sun_azimuth_image_deg` of the tile), brightness (`albedo_factor`, `contrast_factor`), camera (`psf_sigma_px`
measured on the tile, its `noise_sigma` on the object, `gain`, `gamma` on both twins), terrain (`landform`), context (`context`,
`+`-joined: `blast-zone` around landers, `impact-scar` around heat shields and backshells, `tracks` behind rovers, `footpaths`
around crewed sites; impact craters always bring ejecta). `object_px` is the object's size in pixels; `shadow_length_m` its
longest shadow; `shadowed_fraction` the share of the crop in shadow. A design only goes into tiles where its shadow stays under 24
px, the upper range common on real hardware (height × tan(incidence) / resolution; `shadow_length_px` is the reach measured on the mask along the sun, from the middle of the body, `shadow_area_px` its area), so tall designs appear only at high sun and Starship (50 m) only on the Moon. Faint HiRISE
tiles with fewer than 20 grey levels are not used as backgrounds.

`split` is the background tile's: **evaluate detectors trained on `natural-terrain_training/` on `validation`
only** (backgrounds never seen in training; validation tiles carry extra injections for that reason).

Limits: the sun azimuth in a raw frame is computed from latitude, incidence and season up to its mirror images, and the right
one picked with the tile's shading (`sun_azimuth_source`; shading and geometry agree within a median of 5° on the Moon, 16° on
Mars). `radiance_scale_dn` is an estimate. Rendered objects are simple parts seen from straight above; new hardware has no real
frame to check against, only the same rules. Real cut-outs carry the lighting of their source frame. Synthetic data: use it to
measure sensitivity, never as ground truth.

## classifier-set_hardware-vs-natural/

Every chip a supervised hardware-vs-natural classifier needs, 256×256 at one scale per body so neither object size in
pixels nor sharpness separates the classes (the native sets mix 0.25 m/px HiRISE hardware crops with 0.5 m/px HiRISE
terrain, for example). `chips_moon-scale_1.0m-px/` is for a Moon classifier (256 m per chip), `chips_mars-scale_0.5m-px/`
for Mars (128 m). Columns: `target` (`hardware` / `natural`), `label` (the fine class), `source`, `synthetic`,
`scale_set`, `body` (`Earth` for the analogues), `source_file` with `source_x0`, `source_y0`, `source_side_px` (where the
chip was cut, in that file's pixels), `source_resolution_m_px`, `resample_factor`, `box_x_min` … `box_y_max` (hardware box
in chip pixels) and `box_inside_frac` (< 1: the object is bigger than the chip and was clipped), `box_confidence` and
`includes_shadow` (from the COCO box), `pixel_corr` and `low_signal` (as in the false-positive pool: 45 chips, 1 %, are
stretched noise rather than terrain), plus the common ones.

| `source` | `target` | What |
|---|---|---|
| `real` | hardware | every labelled trace of `human-traces_labels/`, re-cut from its crop at the fixed scale, centred on the box; `label` = its class |
| `synthetic` | hardware | synthetic injections of the train split, centred on the object; `label` = the injection's `object_class` (incl. `habitat`, `power` for new designs) |
| `before-arrival` | natural | the hardware sites before arrival (the `natural-terrain` chips of `human-traces_labels/`) |
| `injection-twin` | natural | the same window of each synthetic injection's clean twin: same ground, no object |
| `orbital-terrain` | natural | two random 256² cells per tile of `natural-terrain_training/fixed-scale/` |
| `earth-analogue` | natural | Earth landforms that look built: dunes, mounded patterned ground, playas, mesas / buttes / hoodoos, joint sets |

`split`: real and before-arrival chips keep the split of `human-traces_labels/` (fixed per 10 km location); terrain chips
the split of their frame; Earth chips one validation site per landform. Synthetic chips and their twins are train only.
Real-sprite injections cut from hardware at a validation location (Apollo 12 / Surveyor 3, Blue Ghost 1, Beagle 2,
InSight, Spirit, Curiosity's landing site) are left out, or the classifier would train on the object it is validated on.
No frame, location or Earth site is on both sides (checked when the set is built).

**Earth analogues** (`earth-hard-negatives_naip.csv`): USDA NAIP aerial photos (public domain) read straight from the cloud
GeoTIFFs of Microsoft Planetary Computer, newest flight over each site, red band (closest to the HiRISE RED and LROC NAC
passbands), stretched 0.5–99.5 percentile over a 256 m window. Moon-scale chips are the whole window at 1.0 m/px;
Mars-scale chips its centre 128 m at 0.5 m/px, only where NAIP is 0.3 m (New Mexico, Colorado; elsewhere NAIP is 0.6 m,
too coarse). Sites are park or wilderness interiors; every chip was looked at and chips showing a road, trail, fence,
building or only forest were dropped, as were three sites with vehicle tracks or roads in most windows. NAIP gives only
the date: `incidence_deg` is the Sun at local solar noon that day (a lower bound; NAIP flies near mid-day), so the
analogues are lit from high and from the south, unlike most lunar frames. Large polygonal ground (periglacial or
desiccation polygons tens of metres across) was looked for at ten US sites and not found at NAIP scale; the only
`polygonal_ground` chips are mounded patterned ground (Mima Mounds).

## natural-terrain_fpr-pool_lroc-nac_hirise/

Unlabelled natural terrain for measuring how often a detector flags natural ground (false positives per chip or per
km²). Never train or tune on it (`split` = `test` everywhere). Picked blindly, unlike the landform-chosen training sets:
Moon tiles over random points spread uniformly over the sphere (one LROC NAC image per point with emission ≤ 25° and
≤ 1.1 m/px: a random incidence bin, then the sharpest image in it; the tile on the point and one neighbour), Mars tiles
from random bin-2 HiRISE observations (emission < 20°; the two halves of the centre CCD). Left out: every frame used
anywhere else in this dataset, everything within 10 km (Moon) / 15 km (Mars) of a catalogued object, landing or impact
site or IAU Statio / astronaut-named feature, everything within 5 km of a training-set target, and HiRISE observations
whose rationale mentions hardware. `tiles_…` are at native resolution with the training sets' stretch (Mk18 can read
them as they are); `chips_…` are every 256×256 cell of each tile at the body's fixed scale, with `tile_file` and the
cell's place in it. HiRISE `rationale` says what the observation targeted.

Chips are kept as a survey would meet them, shadows and noise included. `low_signal` = `yes` marks chips that are noise,
not terrain: deep-shadow or near-terminator frames whose stretch blows up sensor noise, saturated or channel-edge HiRISE
strips. It comes from `pixel_corr`, the correlation of each pixel with its neighbours (~0.9 on terrain), below 0.6 on the
Moon and 0.45 on Mars, thresholds set by looking at the chips on either side: 261 Moon chips (10 %) and 72 Mars chips
(3 %). `dark_frac` (share of pixels below 10 DN) and `chip_std` (DN spread) are given too. Report a false-positive rate
with and without the low-signal chips. Some HiRISE chips keep the CCD channel-edge column pattern the training tiles also
have. Rerunning `xenarch_fpr_pool.py --moon N --mars N` extends the pool with the same random sequence.

## Known label errors and gaps

Errors we know of, and what to do about them:

| Where | Problem | What to do |
|---|---|---|
| `crops_…/mars_hirise/spirit_hirise/ESP_012787_1650_spirit.png` | labelled `before_arrival` but already shows Spirit (it reached Troy in late April 2009) | never use it as a negative; `human-traces_labels/` and the classifier set already leave it out |
| crop `metadata.csv` `obj_x`, `obj_y`; catalog / crop `position_note` | the nominal object pixel is off by up to ~1,300 px in LROC NAC crops (linear interpolation between ODE footprint corners rounded to 0.01°) and 100–400 m in HiRISE crops (map projections disagree frame to frame). Until v1.0 the note said "about ±60 px": wrong, now "up to ±1300 px" | never box or score the object at the nominal pixel; use the COCO boxes |
| catalog `object` containing "candidate" | 6 unconfirmed positions: Apollo 14 LM ascent stage, SMART-1, Chang'e 1, Luna 9 (two rival positions, Pinault and Egorov: at most one is right), Mars 3 | do not count a miss at these as a false negative |
| COCO `confidence` = `low` | 23 boxes (22 Moon: Hakuto-R 1, Ranger 8 and Surveyor 7 three each, Apollo 14 LRRR, Yutu, Luna 9, Surveyor 3 retrorocket two each, …; 1 Mars: the Perseverance descent stage) could be a boulder | treat as candidates; filter on `box_confidence` in `human-traces_labels/` and the classifier set |
| COCO `confidence` = `medium` | 83 boxes: right size and shadow at the predicted position, no independent confirmation; on track boxes, LRV tracks and footpaths may be mixed | likely, not certain |
| track classes | footpaths and rover tracks are boxed only where unmistakable (one to three segments per site): 7 + 7 label chips, and none for Lunokhod, Yutu-2, Perseverance, Spirit, Opportunity | too few to train or score a track class on its own |
| COCO category `apollo11_lrrr` | an id with no row in `sites.csv` | look it up under `apollo11_lm` |
| LROC NAC terrain `lat`, `lon_east` | the target's coordinates, not the tile centre: tiles 1–3 are neighbours across the strip, 0.4–1.8 km away | use `line0`, `sample0` and the source image for exact positions |
| HiRISE terrain / pool `resolution_m_px` | the RDR map scale of the bin-2 observation (0.5); the true ground sample of an EDR channel varies a little with altitude and emission | fine for scale bins, not for metrology |
| OHRC `incidence_deg` | computed (Meeus), not archived; no `emission_deg`, `phase_deg` | ~0.1–0.3° error |
| Earth analogue `incidence_deg` | the Sun at local solar noon on the flight date (NAIP gives no time): a lower bound | true incidence is a few degrees higher |

Gaps in the labels:

- **29 catalogued objects have crops but no box**: Chang'e 4, 5 and 6; Luna 9 (Egorov position), 16, 17, 20, 21, 23, 24; Lunokhod 2;
  Yutu-2; Chandrayaan-3 Pragyan; IM-1 Odysseus; IM-2 Athena; Surveyor 5 and its retrorocket; the Apollo 12, 14 and 16 PSE; GRAIL Ebb
  and Flow; LADEE; LCROSS Centaur; the 2025 Falcon 9 upper stage; on Mars Ingenuity, Zhurong, Schiaparelli and Mars 3. At ~1 m/px
  only craters appear among the candidates, or no published labelled image exists to confirm one.
- **194 hardware crops carry `unboxed_reason`** (111 Moon, 83 Mars): mostly the object cannot be told from rocks or craters at that
  resolution and viewing angle (~57 %), or the lighting hides it (grazing sun, shadow, saturation: ~22 %). Most Mars rover frames
  are among them: a rover is ~12 px at 0.25 m/px.
- **Not catalogued at all** (no published position): Luna 13; the Apollo 15 and 17 LM ascent stages; Kaguya, Chandrayaan-1 MIP,
  Lunar Prospector; the Chang'e 5 and 6 ascenders; Curiosity's and Phoenix's heat shields and backshells; Schiaparelli's and
  Tianwen-1's parachutes and shields; Spirit's and Opportunity's landing hardware.
- **The natural-terrain sets were never checked tile by tile for hardware.** Known sites were excluded by distance (10 km Moon,
  15 km Mars) and by HiRISE rationale; an uncatalogued crash site or a piece of debris could still be in a tile. The legacy set has
  no hardware exclusion at all.
- **Synthetic injections are models, not observations**: rendered designs are simple parts seen from straight above, kept
  softer than real hardware on purpose; new designs (`habitat`, `power`) have no real frame to check against.

## Data limitations

Coverage per body:

| | Moon | Mars | Earth |
|---|---|---|---|
| natural terrain | 445 LROC NAC tiles from 132 frames (0.4–1.8 m/px), 68 % within 30° of the equator and 79 % on the near side; 300 OHRC tiles (0.23–0.26 m/px) from only 3 scenes, all 62–74° S and all at incidence 75–83° | 384 HiRISE tiles from 96 observations, bin 2 only (0.5 m/px), raw EDR (uncalibrated, channel-edge column pattern), spread over latitude and season | — |
| sun | LROC incidence mostly 45–75° (15 tiles under 30°) | incidence 30–90° (none under 30°) | high sun from the south (NAIP, noon) |
| fixed scale | 1.0 m/px: 89 LROC tiles coarser than 1.1 m/px left out | 0.5 m/px: everything | 162 chips at the Moon's scale, 42 at Mars' (only New Mexico and Colorado have 0.3 m NAIP) |
| hardware ground truth | 78 objects, Apollo-heavy; 232 hardware crops, 168 boxes | 22 objects; 247 hardware crops, 170 boxes; hardware crops are calibrated RDR at 0.25 m/px | — |
| classifier set (validation hardware) | 24 real chips from few locations | 59 real chips | — |
| false-positive pool | 2,619 chips (172 km²) from 150 LROC NAC frames at random points, ≤ 1.1 m/px; 10 % low-signal | 2,400 chips (39 km²) from 150 random bin-2 observations; 3 % low-signal | — |

Known biases and shortcut risks:

- **HiRISE targets are chosen by the HiRISE team** (the terrain set by their rationale, the pool by random observation): both lean
  toward scientifically interesting ground, not the average Martian surface.
- **Mars processing differs between the classes**: hardware crops (and their before-arrival negatives) are calibrated,
  map-projected RDRs; terrain tiles, the injections' backgrounds and the pool are raw EDR channels. A classifier could learn
  processing instead of hardware: compare its score on `before-arrival` (RDR, natural) with `orbital-terrain` (EDR, natural).
- **Stretch**: hardware crops are stretched over 2048², terrain tiles over 1024² (LROC) or 1024×512 (HiRISE); chips inherit it.
- **Earth analogues** are the red band of a four-band aerial camera, lit from high and from the south, from the continental US only;
  some sites have vegetation. Large polygonal ground (Arctic ice-wedge or giant desiccation polygons) is not in NAIP's reach.
- **Class balance**: track and footpath classes have 7 chips each; `habitat` and `power` exist only as synthetic chips; only 201 Moon
  synthetic chips reach the 1.0 m/px scale (the rest are coarser or were cut from hardware at a validation location).

Not covered at all:

- **Icy moons** (Europa, Enceladus, Ganymede, Titan) and **Mercury, Venus, Phobos and small bodies**. For the icy moons no imagery at
  hardware scale exists: Galileo's and Cassini's best frames are a few metres per pixel or coarser over small areas, Titan is seen
  only through haze or by radar, Venus only by radar. A detector for these bodies could be tested on synthetic injections only.
- Other cameras: Kaguya TC and Chang'e 2 are absent; Clementine, Chandrayaan-2 TMC-2, CTX and MOC are in the legacy set only, far
  coarser than hardware. No digital elevation models, and no before/after change pairs beyond the before-arrival crops.

## Versions

Each release is a tag of this dataset: load it with `revision="<tag>"` (`hf_hub_download(…, revision="v1.0")`,
`load_dataset("jules1235813/xenarch", "<config>", revision="v1.0")`). `manifest_<tag>.csv` lists every file of the
release with its size and SHA-256 (all files but this README and the manifest itself).

| Tag | Date | Contents |
|---|---|---|
| `v1.0` | 2026-11-21 | First frozen release: natural terrain (LROC NAC, OHRC, HiRISE, legacy) and its fixed-scale copy; hardware catalog, crops, COCO boxes; trace labels; synthetic injections; classifier set with Earth analogues; false-positive pool. OHRC incidence filled; `position_note` corrected. |

## Credit

Moon: NASA / GSFC / Arizona State University (LROC); ISRO (Chandrayaan-2 OHRC, via the Internet Archive mirror).
Mars: NASA / JPL / University of Arizona (HiRISE). Earth: USDA Farm Production and Conservation (NAIP), served by
Microsoft Planetary Computer.
Legacy set: NASA PDS (Clementine, MRO CTX / HiRISE, MGS MOC), ISRO (Chandrayaan-2 TMC-2).
Source data are public domain; this compilation is CC0.
