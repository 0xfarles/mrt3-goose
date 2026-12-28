# Curated Goose Audio Batches (`audio/`)

Manifest of lossless soundboard FLAC batches curated for MRT3 fine-tuning and Gate 4 ear evaluation. All audio files remain strictly gitignored; this file tracks the exact song, date, venue, duration, and source format in each batch.

## Summary

| Batch | Era / Year | Directory | Tracks | Total Duration | Size | Hi-Res (48k/96k) | Purpose |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Batch 2018** | 2018 | `audio/batch_2018/` | 28 | 353.3 min (5.89 hrs) | 2.38 GB | 16 / 28 | Early 4-piece club era (Peter on keys behind Rick's lone guitar + classic funk/disco jams) |
| **Batch 2019** | 2019 | `audio/batch_2019/` | 24 | 415.9 min (6.93 hrs) | 2.91 GB | 24 / 24 | Breakout 4-piece era (*Peach Fest*, *Buffalo* LP, *Mousetrap*, *Goosemas VI*, 100% native 48 kHz) |
| **Batch 2022** | 2022 | `audio/batch_2022/` | 23 | 503.1 min (8.38 hrs) | 3.63 GB | 16 / 23 | *Dripfield* era — all 4 2022 JOTY Final Four jams + Cleveland/Fillmore/Legend Valley/Chrysalis/Red Rocks/NYE |
| **Batch 1** | 2023 | `audio/batch1/` | 17 | 383.9 min (6.40 hrs) | 2.75 GB | 13 / 17 | 2023 Jam of the Year / top-tier heaters (`goose_batch1_r16`) |
| **Batch 2** | 2023 | `audio/batch2/` | 21 | 369.0 min (6.15 hrs) | 2.68 GB | 17 / 21 | 2023 user favorites + melodic/chordal/quiet-to-build dynamics (0 overlap with Batch 1) |
| **Batch 2024** | 2024 | `audio/batch_2024/` | 21 | 455.7 min (7.59 hrs) | 3.46 GB | 8 / 21 | 2024 Cotter-era debut tour & Summer Tour heaters (standalone or combined) |
| **Batch 2026** | 2026 | `audio/raw_flac_cotter26/` | 46 | 774.9 min (12.91 hrs) | 16.86 GB | 46 / 46 | Pure 4-piece Cotter Ellis (post-March 2025, 0 guests, 96k/24-bit, excludes unseen-8) |
| **Heldout Eval** | 2023 | `audio/heldout_eval/` | 3 | 69.5 min (1.16 hrs) | 0.50 GB | 1 / 3 | Unseen 2023 recordings reserved strictly for Gate 4 A/B ear evaluation |
| **Total 2023 Train (B1+B2)** | **2023** | — | **38** | **752.9 min (12.55 hrs)** | **5.43 GB** | **30 / 38** | Full 38-song 2023 Ben-era corpus (0.0000% clipping) |
| **Total All Curated Train** | **2018–2019, 2022–2024, 2026** | — | **180** | **3255.8 min (54.26 hrs)** | **34.67 GB** | **140 / 180** | Complete 6-year multi-era corpus (stand-alone per year or combined mega-LoRA) |

---

## Batch 2018 (`audio/batch_2018/`)

28 unique 2018 early 4-piece club-era tracks (Peter on Clav/Nord/organ behind Rick's lone guitar, no percussionist yet) blending core 2018 originals with signature funk/disco cover jams (16/28 native 48 kHz, virtually 0% clipping).

| # | Song | Date | Venue | Duration | Format | Filename |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | Crosseyed & Painless | 2018-02-02 | The Octave, Covington, KY | 13:09 | 44.1 kHz / 16-bit | `2018-02-02__Goose - 2018-02-02 Covington, KY - 07 Crosseyed & Painless.flac` |
| 2 | So Ready | 2018-02-15 | The Octave, Covington, KY | 12:49 | 44.1 kHz / 16-bit | `2018-02-15__Goose - 2018-02-15 Covington, KY - 10 So Ready.flac` |
| 3 | Let's Dance | 2018-02-15 | The Octave, Covington, KY | 14:22 | 44.1 kHz / 16-bit | `2018-02-15__Goose - 2018-02-15 Covington, KY - 12 Let's Dance.flac` |
| 4 | A Western Sun | 2018-03-30 | Saratoga Springs, NY | 07:19 | 44.1 kHz / 16-bit | `2018-03-30__Goose - 2018-03-30 Saratoga Springs, NY - 05 A Western Sun.flac` |
| 5 | Madhuvan | 2018-04-21 | Cattivo, Pittsburgh, PA | 15:57 | 48 kHz / 16-bit | `2018-04-21__Goose - 2018-04-21 Pittsburgh, PA - 01 Madhuvan.flac` |
| 6 | All I Need | 2018-04-21 | Cattivo, Pittsburgh, PA | 20:23 | 48 kHz / 16-bit | `2018-04-21__Goose - 2018-04-21 Pittsburgh, PA - 06 All I Need.flac` |
| 7 | Lead the Way | 2018-04-21 | Cattivo, Pittsburgh, PA | 09:15 | 48 kHz / 16-bit | `2018-04-21__Goose - 2018-04-21 Pittsburgh, PA - 07 Lead the Way.flac` |
| 8 | Dark Horse | 2018-04-21 | Cattivo, Pittsburgh, PA | 08:58 | 48 kHz / 16-bit | `2018-04-21__Goose - 2018-04-21 Pittsburgh, PA - 14 Dark Horse.flac` |
| 9 | Turned Clouds | 2018-04-21 | Cattivo, Pittsburgh, PA | 07:46 | 48 kHz / 16-bit | `2018-04-21__Goose - 2018-04-21 Pittsburgh, PA - 16 Turned Clouds.flac` |
| 10 | Into The Myst | 2018-06-01 | The Octave, Covington, KY | 11:51 | 44.1 kHz / 16-bit | `2018-06-01__Goose - 2018-06-01 Covington, KY - 14 Into The Myst.flac` |
| 11 | Elizabeth | 2018-06-02 | The Octave, Covington, KY | 10:00 | 44.1 kHz / 16-bit | `2018-06-02__Goose - 2018-06-02 Covington, KY - 04 Elizabeth.flac` |
| 12 | Sco-Mule | 2018-06-02 | The Octave, Covington, KY | 07:44 | 44.1 kHz / 16-bit | `2018-06-02__Goose - 2018-06-02 Covington, KY - 07 Sco-Mule.flac` |
| 13 | Elmeg The Wise | 2018-06-02 | The Octave, Covington, KY | 10:36 | 44.1 kHz / 16-bit | `2018-06-02__Goose - 2018-06-02 Covington, KY - 09 Elmeg The Wise.flac` |
| 14 | Flodown | 2018-06-02 | The Octave, Covington, KY | 10:23 | 44.1 kHz / 16-bit | `2018-06-02__Goose - 2018-06-02 Covington, KY - 10 Flodown.flac` |
| 15 | Boogie On Reggae Woman | 2018-06-02 | The Octave, Covington, KY | 14:17 | 44.1 kHz / 16-bit | `2018-06-02__Goose - 2018-06-02 Covington, KY - 11 Boogie On Reggae Woman.flac` |
| 16 | Factory Fiction | 2018-06-02 | The Octave, Covington, KY | 13:54 | 44.1 kHz / 16-bit | `2018-06-02__Goose - 2018-06-02 Covington, KY - 15 Factory Fiction.flac` |
| 17 | No Rain | 2018-09-21 | Resonance Music Festival, Thornville, OH | 13:53 | 48 kHz / 16-bit | `2018-09-21__Goose - 2018-09-21 Resonance Music Festival, Thornville, OH - 01 No Rain.flac` |
| 18 | Jive Lee | 2018-09-21 | Resonance Music Festival, Thornville, OH | 13:22 | 48 kHz / 16-bit | `2018-09-21__Goose - 2018-09-21 Resonance Music Festival, Thornville, OH - 03 Jive Lee.flac` |
| 19 | Butter Rum | 2018-10-26 | BRYAC (Netflox & Chill), Bridgeport, CT | 08:28 | 48 kHz / 16-bit | `2018-10-26__Goose - 2018-10-26 BRYAC, Bridgeport, CT - 04 Butter Rum.flac` |
| 20 | Jive II | 2018-10-26 | BRYAC (Netflox & Chill), Bridgeport, CT | 09:49 | 48 kHz / 16-bit | `2018-10-26__Goose - 2018-10-26 BRYAC, Bridgeport, CT - 05 Jive II.flac` |
| 21 | Indian River | 2018-10-26 | BRYAC (Netflox & Chill), Bridgeport, CT | 11:11 | 48 kHz / 16-bit | `2018-10-26__Goose - 2018-10-26 BRYAC, Bridgeport, CT - 08 Indian River.flac` |
| 22 | Wysteria Lane | 2018-10-26 | BRYAC (Netflox & Chill), Bridgeport, CT | 21:32 | 48 kHz / 16-bit | `2018-10-26__Goose - 2018-10-26 BRYAC, Bridgeport, CT - 11 Wysteria Lane.flac` |
| 23 | Disco Inferno | 2018-10-26 | BRYAC (Netflox & Chill), Bridgeport, CT | 12:41 | 48 kHz / 16-bit | `2018-10-26__Goose - 2018-10-26 BRYAC, Bridgeport, CT - 12 Disco Inferno.flac` |
| 24 | Arcadia | 2018-10-27 | BRYAC (Netflox & Chill), Bridgeport, CT | 17:37 | 48 kHz / 16-bit | `2018-10-27__Goose - 2018-10-27 BRYAC, Bridgeport, CT - 05 Arcadia.flac` |
| 25 | Hot Tea | 2018-10-27 | BRYAC (Netflox & Chill), Bridgeport, CT | 13:36 | 48 kHz / 16-bit | `2018-10-27__Goose - 2018-10-27 BRYAC, Bridgeport, CT - 07 Hot Tea.flac` |
| 26 | Doc Brown | 2018-10-27 | BRYAC (Netflox & Chill), Bridgeport, CT | 12:36 | 48 kHz / 16-bit | `2018-10-27__Goose - 2018-10-27 BRYAC, Bridgeport, CT - 10 Doc Brown.flac` |
| 27 | Creatures | 2018-10-27 | BRYAC (Netflox & Chill), Bridgeport, CT | 17:13 | 48 kHz / 16-bit | `2018-10-27__Goose - 2018-10-27 BRYAC, Bridgeport, CT - 11 Creatures.flac` |
| 28 | Yeti | 2018-12-14 | Madison Live, Covington, KY | 12:38 | 44.1 kHz / 16-bit | `2018-12-14__Goose - 2018-12-14 Madison Live, Covington, KY - 04 Yeti.flac` |

---

## Batch 2019 (`audio/batch_2019/`)

24 curated 2019 breakout-year tracks spanning the band's most revered 4-piece shows (*Peach Music Festival*, *Buffalo* LP at Nietzsche's, *The Mousetrap*, *Goosemas VI*, *The Summit*, *Wilkes-Barre*, *Lincoln Hall*, *St. Louis*) — **24/24 native 48 kHz** and **0.0000% clipping** across every track.

| # | Song | Date | Venue | Duration | Format | Filename |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | Jive Lee | 2019-07-11 | Doc Taylor's, Virginia Beach, VA | 14:55 | 48 kHz / 16-bit | `2019-07-11__Goose - 2019-07-11 Doc Taylor's, Virginia Beach, VA - 10 Jive Lee.flac` |
| 2 | Mississippi Half-Step Uptown Toodeloo | 2019-07-27 | The Peach Music Festival, Scranton, PA | 11:20 | 48 kHz / 16-bit | `2019-07-27__Goose - 2019-07-27 The Peach Music Festival, Scranton, PA - 05 Mississippi Half-Step Uptown Toodeloo.flac` |
| 3 | Arcadia | 2019-07-27 | The Peach Music Festival, Scranton, PA | 09:14 | 48 kHz / 16-bit | `2019-07-27__Goose - 2019-07-27 The Peach Music Festival, Scranton, PA - 06 Arcadia.flac` |
| 4 | Hot Tea | 2019-08-10 | The Mousetrap, Indianapolis, IN | 17:14 | 48 kHz / 16-bit | `2019-08-10__Goose - 2019-08-10 The Mousetrap, Indianapolis, IN - 02 Hot Tea.flac` |
| 5 | Flodown | 2019-08-17 | Birds of a Feather, Morning View, KY | 11:33 | 48 kHz / 16-bit | `2019-08-17__goo190817d1_03_Flodown.flac` |
| 6 | Time to Flee | 2019-10-18 | Parish Public House, Albany, NY | 17:18 | 48 kHz / 16-bit | `2019-10-18__goo191018d1_01_Time_to_Flee.flac` |
| 7 | A Western Sun | 2019-10-25 | River Street Jazz Cafe, Wilkes-Barre, PA | 15:04 | 48 kHz / 16-bit | `2019-10-25__05 A Western Sun.flac` |
| 8 | Into the Myst | 2019-10-25 | River Street Jazz Cafe, Wilkes-Barre, PA | 17:34 | 48 kHz / 16-bit | `2019-10-25__07 Into the Myst.flac` |
| 9 | Wysteria Lane | 2019-11-10 | The Broadberry, Richmond, VA | 20:22 | 48 kHz / 16-bit | `2019-11-10__01. Wysteria Lane.flac` |
| 10 | All I Need | 2019-11-15 | The Summit, Columbus, OH | 27:45 | 48 kHz / 16-bit | `2019-11-15__02 All I Need.flac` |
| 11 | Turned Clouds | 2019-11-15 | The Summit, Columbus, OH | 14:09 | 48 kHz / 16-bit | `2019-11-15__12 Turned Clouds.flac` |
| 12 | Atlas | 2019-11-16 | Nietzsche's, Buffalo, NY | 15:08 | 48 kHz / 16-bit | `2019-11-16__01_Atlas.flac` |
| 13 | Arcadia | 2019-11-16 | Nietzsche's, Buffalo, NY | 23:20 | 48 kHz / 16-bit | `2019-11-16__02_Arcadia.flac` |
| 14 | Drive | 2019-11-16 | Nietzsche's, Buffalo, NY | 30:59 | 48 kHz / 16-bit | `2019-11-16__04_Drive.flac` |
| 15 | Slow Ready | 2019-11-16 | Nietzsche's, Buffalo, NY | 13:32 | 48 kHz / 16-bit | `2019-11-16__07_Slow_Ready.flac` |
| 16 | Elizabeth | 2019-12-11 | The Bootleg, St. Louis, MO | 17:28 | 48 kHz / 16-bit | `2019-12-11__Goose - 2019-12-11 The Bootleg, St. Louis, MO - 05 Elizabeth.flac` |
| 17 | Creatures | 2019-12-12 | Lincoln Hall, Chicago, IL | 19:55 | 48 kHz / 16-bit | `2019-12-12__Goose - 2019-12-12 Lincoln Hall, Chicago, IL - 06 Creatures.flac` |
| 18 | Crosseyed and Painless | 2019-12-14 | The Mousetrap, Indianapolis, IN | 23:18 | 48 kHz / 16-bit | `2019-12-14__Goose - 2019-12-14 The Mousetrap, Indianapolis, IN - 02 Crosseyed and Painless.flac` |
| 19 | Indian River | 2019-12-14 | The Mousetrap, Indianapolis, IN | 11:54 | 48 kHz / 16-bit | `2019-12-14__Goose - 2019-12-14 The Mousetrap, Indianapolis, IN - 05 Indian River.flac` |
| 20 | Madhuvan | 2019-12-14 | The Mousetrap, Indianapolis, IN | 23:11 | 48 kHz / 16-bit | `2019-12-14__Goose - 2019-12-14 The Mousetrap, Indianapolis, IN - 06 Madhuvan.flac` |
| 21 | So Ready | 2019-12-14 | The Mousetrap, Indianapolis, IN | 15:24 | 48 kHz / 16-bit | `2019-12-14__Goose - 2019-12-14 The Mousetrap, Indianapolis, IN - 14 So Ready.flac` |
| 22 | White Lights | 2019-12-14 | The Mousetrap, Indianapolis, IN | 13:05 | 48 kHz / 16-bit | `2019-12-14__Goose - 2019-12-14 The Mousetrap, Indianapolis, IN - 16 White Lights.flac` |
| 23 | Tumble | 2019-12-21 | Wall Street Theater (Goosemas VI), Norwalk, CT | 17:25 | 48 kHz / 16-bit | `2019-12-21__03. Tumble.flac` |
| 24 | Arrow | 2019-12-21 | Wall Street Theater (Goosemas VI), Norwalk, CT | 14:48 | 48 kHz / 16-bit | `2019-12-21__13. Arrow.flac` |

---

## Batch 2022 (`audio/batch_2022/`)

23 curated 2022 *Dripfield*-era tracks featuring all four 2022 Jam of the Year Final Four jams (`6/15 Madhuvan`, `1/30 Wysteria Lane`, `6/10 All I Need`, `2/12 Red Bird`) alongside landmark shows from Cleveland, Philadelphia, Legend Valley, Chrysalis, Red Rocks, Goosemas IX, and Cincinnati NYE (16/23 native 48 kHz, ultra-wide stereo mixes, virtually 0% clipping; excludes Nov TAB sit-ins).

| # | Song | Date | Venue | Duration | Format | Filename |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | Wysteria Lane | 2022-01-30 | Regency Ballroom, San Francisco, CA | 18:52 | 44.1 kHz / 16-bit | `2022-01-30__goo220130d1_04_Wysteria_Lane.flac` |
| 2 | Red Bird | 2022-02-12 | Stage AE, Pittsburgh, PA | 23:26 | 44.1 kHz / 16-bit | `2022-02-12__goo220212d1_04_Red_Bird.flac` |
| 3 | Tumble | 2022-03-10 | Agora Theatre, Cleveland, OH | 29:25 | 48 kHz / 16-bit | `2022-03-10__Goose - 2022-03-10 Agora Theatre, Cleveland, OH - 01 Tumble.flac` |
| 4 | Rockdale | 2022-03-10 | Agora Theatre, Cleveland, OH | 25:11 | 48 kHz / 16-bit | `2022-03-10__Goose - 2022-03-10 Agora Theatre, Cleveland, OH - 05 Rockdale.flac` |
| 5 | Dripfield | 2022-03-10 | Agora Theatre, Cleveland, OH | 28:32 | 48 kHz / 16-bit | `2022-03-10__Goose - 2022-03-10 Agora Theatre, Cleveland, OH - 10 Dripfield.flac` |
| 6 | This Old Sea | 2022-03-12 | The Fillmore, Philadelphia, PA | 17:33 | 44.1 kHz / 16-bit | `2022-03-12__09 - This Old Sea.flac` |
| 7 | Factory Fiction | 2022-03-12 | The Fillmore, Philadelphia, PA | 26:48 | 44.1 kHz / 16-bit | `2022-03-12__10 - Factory Fiction.flac` |
| 8 | Creatures | 2022-06-10 | Legend Valley, Thornville, OH | 24:50 | 48 kHz / 16-bit | `2022-06-10__Goose - 2022-06-10 Legend Valley, Thornville, OH - 05 Creatures.flac` |
| 9 | All I Need | 2022-06-10 | Legend Valley, Thornville, OH | 35:28 | 48 kHz / 16-bit | `2022-06-10__Goose - 2022-06-10 Legend Valley, Thornville, OH - 07 All I Need.flac` |
| 10 | Arrow | 2022-06-11 | Legend Valley, Thornville, OH | 23:55 | 48 kHz / 16-bit | `2022-06-11__Goose - 2022-06-11 Legend Valley, Thornville, OH - 06 Arrow.flac` |
| 11 | Animal | 2022-06-11 | Legend Valley, Thornville, OH | 22:47 | 48 kHz / 16-bit | `2022-06-11__Goose - 2022-06-11 Legend Valley, Thornville, OH - 07 Animal.flac` |
| 12 | Madhuvan | 2022-06-15 | Red Hat Amphitheater, Raleigh, NC | 28:41 | 48 kHz / 16-bit | `2022-06-15__06 Madhuvan.flac` |
| 13 | Earthling or Alien? | 2022-08-13 | Chrysalis, Columbia, MD | 25:04 | 44.1 kHz / 16-bit | `2022-08-13__07 - Earthling or Alien_.flac` |
| 14 | Silver Rising | 2022-08-18 | Red Rocks Amphitheatre, Morrison, CO | 09:08 | 44.1 kHz / 16-bit | `2022-08-18__Goose - 2022-08-18 Red Rocks Amphitheater, Morrison, CO - 02 Silver Rising.flac` |
| 15 | Elmeg The Wise | 2022-08-18 | Red Rocks Amphitheatre, Morrison, CO | 17:44 | 44.1 kHz / 16-bit | `2022-08-18__Goose - 2022-08-18 Red Rocks Amphitheater, Morrison, CO - 15 Elmeg The Wise.flac` |
| 16 | 726 | 2022-10-01 | Pullman Yards, Atlanta, GA | 08:57 | 48 kHz / 16-bit | `2022-10-01__12 - 726.flac` |
| 17 | Drive | 2022-12-16 | 1STBANK Center (Goosemas IX), Broomfield, CO | 17:15 | 48 kHz / 16-bit | `2022-12-16__05 - Drive.flac` |
| 18 | Pancakes | 2022-12-16 | 1STBANK Center (Goosemas IX), Broomfield, CO | 19:11 | 48 kHz / 16-bit | `2022-12-16__08 - Pancakes.flac` |
| 19 | Echo of a Rose | 2022-12-30 | Andrew J. Brady Center, Cincinnati, OH | 23:35 | 48 kHz / 16-bit | `2022-12-30__06 - Echo of a Rose.flac` |
| 20 | Arcadia | 2022-12-30 | Andrew J. Brady Center, Cincinnati, OH | 23:06 | 48 kHz / 16-bit | `2022-12-30__09 - Arcadia.flac` |
| 21 | Slow Ready | 2022-12-30 | Andrew J. Brady Center, Cincinnati, OH | 15:20 | 48 kHz / 16-bit | `2022-12-30__10 - Slow Ready.flac` |
| 22 | Hungersite | 2022-12-31 | Andrew J. Brady Center, Cincinnati, OH | 16:30 | 48 kHz / 16-bit | `2022-12-31__03 - Hungersite.flac` |
| 23 | The Empress of Organos | 2022-12-31 | Andrew J. Brady Center, Cincinnati, OH | 21:46 | 48 kHz / 16-bit | `2022-12-31__13 - The Empress of Organos.flac` |

---

## Batch 1 (`audio/batch1/`)

17 unique 2023 Goose jams selected from top-tier / Jam of the Year bracket shows (`strict_clean_guitar` QA yield: 86 vocal-free slices / 173.6 min — 84 green, 2 yellow, 0 red).

| # | Song | Date | Venue | Duration | Format | Filename |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | Earthling or Alien? | 2023-03-08 | The Capitol Theatre, Port Chester, NY | 18:44 | 44.1 kHz / 16-bit | `2023-03-08__06. Earthling or Alien_.flac` |
| 2 | The Old Man's Boat | 2023-03-24 | The Met, Philadelphia, PA | 14:16 | 48 kHz / 16-bit | `2023-03-24__05 - The Old Man's Boat.flac` |
| 3 | Echo of a Rose | 2023-03-24 | The Met, Philadelphia, PA | 28:45 | 48 kHz / 16-bit | `2023-03-24__09 - Echo of a Rose.flac` |
| 4 | Turned Clouds | 2023-03-24 | The Met, Philadelphia, PA | 15:42 | 48 kHz / 16-bit | `2023-03-24__10 - Turned Clouds.flac` |
| 5 | All I Need | 2023-03-26 | Agora Theatre, Cleveland, OH | 26:16 | 48 kHz / 16-bit | `2023-03-26__01 - All I Need.flac` |
| 6 | Cleveland Jam | 2023-03-26 | Agora Theatre, Cleveland, OH | 11:27 | 48 kHz / 16-bit | `2023-03-26__10 - Cleveland Jam.flac` |
| 7 | Arrow | 2023-03-26 | Agora Theatre, Cleveland, OH | 24:51 | 48 kHz / 16-bit | `2023-03-26__13 - Arrow.flac` |
| 8 | Madhuvan | 2023-04-01 | Ryman Auditorium, Nashville, TN | 29:42 | 48 kHz / 16-bit | `2023-04-01__07 - Madhuvan.flac` |
| 9 | Borne | 2023-04-13 | The Sylvee, Madison, WI | 26:56 | 44.1 kHz / 16-bit | `2023-04-13__Goose - 2023-04-13 The Sylvee, Madison, WI - 05 Borne.flac` |
| 10 | Hungersite | 2023-04-14 | The Salt Shed, Chicago, IL | 33:36 | 48 kHz / 16-bit | `2023-04-14__08 - Hungersite.flac` |
| 11 | Jeff Engborg | 2023-04-21 | Knitting Factory, Boise, ID | 17:59 | 44.1 kHz / 16-bit | `2023-04-21__Goose - 2023-04-21 Knitting Factory, Boise, ID - 11 Jeff Engborg.flac` |
| 12 | Feel It Now | 2023-04-22 | Paramount Theatre, Seattle, WA | 14:20 | 48 kHz / 16-bit | `2023-04-22__13 - Feel It Now.flac` |
| 13 | The Empress of Organos | 2023-04-25 | McDonald Theatre, Eugene, OR | 26:52 | 48 kHz / 16-bit | `2023-04-25__06 - The Empress of Organos.flac` |
| 14 | Rosewood Heart | 2023-04-25 | McDonald Theatre, Eugene, OR | 20:27 | 48 kHz / 16-bit | `2023-04-25__07 - Rosewood Heart.flac` |
| 15 | Arcadia | 2023-04-25 | McDonald Theatre, Eugene, OR | 22:45 | 48 kHz / 16-bit | `2023-04-25__09 - Arcadia.flac` |
| 16 | Hot Tea | 2023-07-06 | Thompson's Point, Portland, ME | 24:12 | 48 kHz / 16-bit | `2023-07-06__09 - Hot Tea.flac` |
| 17 | Thatch | 2023-09-22 | KettleHouse Amphitheater, Bonner, MT | 27:07 | 44.1 kHz / 16-bit | `2023-09-22__07 Thatch.flac` |

---

## Batch 2 (`audio/batch2/`)

21 additional unique 2023 Goose songs curated from user favorites and dynamic/chordal variety (zero overlap with Batch 1 or Heldout Eval).

| # | Song | Date | Venue | Duration | Format | Filename |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | This Old Sea | 2023-01-15 | Moon Palace, Riviera Maya, MX | 17:18 | 48 kHz / 16-bit | `2023-01-15__13 - This Old Sea.flac` |
| 2 | Drive | 2023-03-08 | The Capitol Theatre, Port Chester, NY | 28:45 | 44.1 kHz / 16-bit | `2023-03-08__10. Drive.flac` |
| 3 | Rockdale | 2023-03-24 | The Met, Philadelphia, PA | 22:02 | 48 kHz / 16-bit | `2023-03-24__01 - Rockdale.flac` |
| 4 | SOS | 2023-03-25 | The Met, Philadelphia, PA | 16:57 | 48 kHz / 16-bit | `2023-03-25__08 - SOS.flac` |
| 5 | Slow Ready | 2023-03-28 | Georgia Theatre, Athens, GA | 20:02 | 48 kHz / 16-bit | `2023-03-28__11 - Slow Ready.flac` |
| 6 | Butterflies | 2023-03-30 | Ryman Auditorium, Nashville, TN | 07:49 | 48 kHz / 16-bit | `2023-03-30__03 - Butterflies.flac` |
| 7 | Wysteria Lane | 2023-03-30 | Ryman Auditorium, Nashville, TN | 28:49 | 48 kHz / 16-bit | `2023-03-30__07 - Wysteria Lane.flac` |
| 8 | Indian River | 2023-04-13 | The Sylvee, Madison, WI | 27:31 | 44.1 kHz / 16-bit | `2023-04-13__Goose - 2023-04-13 The Sylvee, Madison, WI - 08 Indian River.flac` |
| 9 | Doctor My Eyes | 2023-04-13 | The Sylvee, Madison, WI | 09:46 | 44.1 kHz / 16-bit | `2023-04-13__Goose - 2023-04-13 The Sylvee, Madison, WI - 09 Doctor My Eyes.flac` |
| 10 | A Western Sun | 2023-04-22 | Paramount Theatre, Seattle, WA | 07:09 | 48 kHz / 16-bit | `2023-04-22__08 - A Western Sun.flac` |
| 11 | White Lights | 2023-04-25 | McDonald Theatre, Eugene, OR | 12:50 | 48 kHz / 16-bit | `2023-04-25__10 - White Lights.flac` |
| 12 | Everything Must Go | 2023-04-28 | The Warfield, San Francisco, CA | 15:06 | 48 kHz / 16-bit | `2023-04-28__05 - Everything Must Go.flac` |
| 13 | Silver Rising | 2023-04-28 | The Warfield, San Francisco, CA | 09:40 | 48 kHz / 16-bit | `2023-04-28__10 - Silver Rising.flac` |
| 14 | Into The Myst | 2023-09-17 | Miller High Life Theatre, Milwaukee, WI | 16:33 | 48 kHz / 16-bit | `2023-09-17__08 - Into The Myst.flac` |
| 15 | Mississippi Half-Step Uptown Toodeloo | 2023-09-20 | Red Butte Garden Amphitheatre, Salt Lake City, UT | 25:15 | 48 kHz / 16-bit | `2023-09-20__07 - Mississippi Half-Step Uptown Toodeloo.flac` |
| 16 | 726 | 2023-09-24 | Cascade Equinox Festival, Redmond, OR | 09:00 | 48 kHz / 16-bit | `2023-09-24__08 726.flac` |
| 17 | Your Ocean | 2023-10-03 | Pepsi Amphitheater, Flagstaff, AZ | 08:26 | 48 kHz / 16-bit | `2023-10-03__12 Your Ocean.flac` |
| 18 | Factory Fiction | 2023-10-06 | Red Rocks Amphitheatre, Morrison, CO | 29:22 | 44.1 kHz / 16-bit | `2023-10-06__Goose - 2023-10-06 Red Rocks Amphitheatre, Morrison, CO - 13 Factory Fiction.flac` |
| 19 | Pancakes | 2023-11-15 | BAaD, Glasgow, UK | 24:21 | 48 kHz / 16-bit | `2023-11-15__08 Pancakes.flac` |
| 20 | Creatures | 2023-12-08 | Hampton Coliseum (Goosemas X), Hampton, VA | 21:52 | 48 kHz / 16-bit | `2023-12-08__Goose - 2023-12-08 Goosemas X, Hampton Coliseum, Hampton, VA - 07 Creatures.flac` |
| 21 | (dawn) | 2023-12-08 | Hampton Coliseum (Goosemas X), Hampton, VA | 10:27 | 48 kHz / 16-bit | `2023-12-08__Goose - 2023-12-08 Goosemas X, Hampton Coliseum, Hampton, VA - 08 (dawn).flac` |

---

## Batch 2024 (`audio/batch_2024/`)

21 curated 2024 Cotter-era jams from the Spring Capitol Theatre debut run and Summer 2024 tour (0.0000% clipping across all tracks; kept in a separate year folder/shard set for standalone 2024 or combined 2023+2024 training).

| # | Song | Date | Venue | Duration | Format | Filename |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | Eminence Front | 2024-04-07 | The Capitol Theatre, Port Chester, NY | 10:26 | 44.1 kHz / 16-bit | `2024-04-07__goo240407d2_01_Eminence_Front.flac` |
| 2 | Into the Myst | 2024-04-08 | The Capitol Theatre, Port Chester, NY | 27:15 | 44.1 kHz / 16-bit | `2024-04-08__03. Into the Myst.flac` |
| 3 | Rosewood Heart | 2024-04-08 | The Capitol Theatre, Port Chester, NY | 25:10 | 44.1 kHz / 16-bit | `2024-04-08__10. Rosewood Heart.flac` |
| 4 | It Burns Within | 2024-04-09 | The Capitol Theatre, Port Chester, NY | 07:36 | 44.1 kHz / 16-bit | `2024-04-09__04. It Burns Within.flac` |
| 5 | Borne | 2024-06-04 | The Factory, St. Louis, MO | 31:04 | 44.1 kHz / 16-bit | `2024-06-04__Goose - 2024-06-04 The Factory, St. Louis, MO - 06 Borne.flac` |
| 6 | Madhuvan | 2024-06-08 | Fiddler's Green, Greenwood Village, CO | 34:16 | 44.1 kHz / 16-bit | `2024-06-08__Goose - 2024-06-08 Fiddler's Green, Greenwood Village, CO - 07 Madhuvan.flac` |
| 7 | Arcadia | 2024-06-10 | Steelhouse, Omaha, NE | 22:06 | 44.1 kHz / 16-bit | `2024-06-10__Goose - 2024-06-10 Steelhouse, Omaha, NE - 13 Arcadia.flac` |
| 8 | Fish In The Sea | 2024-06-15 | CMAC, Canandaigua, NY | 14:17 | 48 kHz / 16-bit | `2024-06-15__08 - Fish In The Sea.flac` |
| 9 | Arrow | 2024-06-16 | Jacobs Pavilion, Cleveland, OH | 28:09 | 48 kHz / 16-bit | `2024-06-16__Goose - 2024-06-16 Jacobs Pavilion, Cleveland, OH - 09 Arrow.flac` |
| 10 | Slow Ready | 2024-06-16 | Jacobs Pavilion, Cleveland, OH | 12:52 | 96 kHz / 16-bit | `2024-06-16__Goose - 2024-06-16 Jacobs Pavilion, Cleveland, OH - 15 Slow Ready.flac` |
| 11 | Indian River | 2024-06-18 | Red Hat Amphitheater, Raleigh, NC | 10:25 | 44.1 kHz / 16-bit | `2024-06-18__Goose - 2024-06-18 Red Hat Amphitheater, Raleigh, NC - 05 Indian River.flac` |
| 12 | Pancakes | 2024-06-18 | Red Hat Amphitheater, Raleigh, NC | 25:53 | 44.1 kHz / 16-bit | `2024-06-18__Goose - 2024-06-18 Red Hat Amphitheater, Raleigh, NC - 08 Pancakes.flac` |
| 13 | Drive | 2024-06-21 | Fox Theatre, Atlanta, GA | 22:26 | 96 kHz / 16-bit | `2024-06-21__Goose - 2024-06-21 Fox Theatre, Atlanta, GA - 05 Drive.flac` |
| 14 | Hungersite | 2024-06-21 | Fox Theatre, Atlanta, GA | 23:22 | 96 kHz / 16-bit | `2024-06-21__Goose - 2024-06-21 Fox Theatre, Atlanta, GA - 08 Hungersite.flac` |
| 15 | Give It Time | 2024-06-21 | Fox Theatre, Atlanta, GA | 08:13 | 96 kHz / 16-bit | `2024-06-21__Goose - 2024-06-21 Fox Theatre, Atlanta, GA - 09 Give It Time.flac` |
| 16 | Tumble | 2024-06-22 | Fox Theatre, Atlanta, GA | 28:46 | 48 kHz / 16-bit | `2024-06-22__07 - Tumble.flac` |
| 17 | Red Bird | 2024-06-22 | Fox Theatre, Atlanta, GA | 25:45 | 48 kHz / 16-bit | `2024-06-22__09 - Red Bird.flac` |
| 18 | Echo of a Rose | 2024-06-23 | Skyla Amphitheatre, Charlotte, NC | 27:59 | 44.1 kHz / 16-bit | `2024-06-23__Goose - 2024-06-23 Skyla Amphitheatre, Charlotte, NC - 08 Echo of a Rose.flac` |
| 19 | Wysteria Lane | 2024-06-26 | Thompson's Point, Portland, ME | 23:53 | 44.1 kHz / 16-bit | `2024-06-26__Goose - 2024-06-26 Thompsons Point, Portland, ME - 09 Wysteria Lane.flac` |
| 20 | In Your Eyes | 2024-06-28 | The Mann, Philadelphia, PA | 25:04 | 44.1 kHz / 16-bit | `2024-06-28__Goose - 2024-06-28 The Mann, Philadelphia, PA - 10 In Your Eyes.flac` |
| 21 | Elmeg The Wise | 2024-06-29 | Forest Hills, Queens, NY | 20:42 | 44.1 kHz / 16-bit | `2024-06-29__Goose - 2024-06-29 Forest Hills, Queens, NY - 09 Elmeg The Wise.flac` |

---

## Heldout Eval (`audio/heldout_eval/`)

3 unseen 2023 songs reserved strictly outside training for Gate 4 ear-first A/B evaluation.

| # | Song | Date | Venue | Duration | Format | Filename |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | Tumble | 2023-04-01 | Ryman Auditorium, Nashville, TN | 21:50 | 48 kHz / 16-bit | `2023-04-01__05 - Tumble.flac` |
| 2 | Red Bird | 2023-06-23 | Louisville Palace Theatre, Louisville, KY | 24:31 | 44.1 kHz / 16-bit | `2023-06-23__10. Red Bird.flac` |
| 3 | Dripfield | 2023-09-26 | Fox Theater, Oakland, CA | 23:10 | 44.1 kHz / 16-bit | `2023-09-26__Goose - 2023-09-26 Fox Theater, Oakland, CA - 10 Dripfield.flac` |

---

## Batch 2026 (`audio/raw_flac_cotter26/` — Curated From `audio/batch_2026/`)

46 curated pure 4-piece Cotter Ellis (post-March 2025, zero percussionist, zero guest horns/sit-ins) 2026 Bandcamp tracks spanning Spring, Summer, Late-Summer, and Fall 2026 — **46/46 native 96 kHz / 24-bit stereo**, virtually 0% clipping, zero collisions with the 8 unseen-title benchmark songs (excludes *So Ready* and tracks < 8:00). Locked 5-track holdout in `configs/cotter_2026_holdouts.yaml`.

| # | Song | Date | Venue | Duration | Format | Filename |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | Dustin Hoffman | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 14:38 | 96 kHz / 24-bit | `2026-04-10__Asheville__02_Dustin_Hoffman.flac` |
| 2 | Spirit of the Dark Horse | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 13:02 | 96 kHz / 24-bit | `2026-04-10__Asheville__03_Spirit_of_the_Dark_Horse.flac` |
| 3 | Rockdale | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 12:31 | 96 kHz / 24-bit | `2026-04-10__Asheville__04_Rockdale.flac` |
| 4 | One In, One Out | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 11:34 | 96 kHz / 24-bit | `2026-04-10__Asheville__05_One_In_One_Out.flac` |
| 5 | Elmeg The Wise | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 22:43 | 96 kHz / 24-bit | `2026-04-10__Asheville__08_Elmeg_The_Wise.flac` |
| 6 | Big Modern! | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 24:34 | 96 kHz / 24-bit | `2026-04-10__Asheville__09_Big_Modern.flac` |
| 7 | Animal | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 15:05 | 96 kHz / 24-bit | `2026-04-10__Asheville__10_Animal.flac` |
| 8 | Good2B | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 17:47 | 96 kHz / 24-bit | `2026-04-10__Asheville__11_Good2B.flac` |
| 9 | Pancakes | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 15:58 | 96 kHz / 24-bit | `2026-04-10__Asheville__12_Pancakes.flac` |
| 10 | Arise | 2026-04-10 | Harrah's Cherokee Center, Asheville NC | 10:11 | 96 kHz / 24-bit | `2026-04-10__Asheville__13_Arise.flac` |
| 11 | Good2B | 2026-04-18 | St. Augustine Amphitheatre, St. Augustine, FL | 29:02 | 96 kHz / 24-bit | `2026-04-18__St_Augustine__08_Good2B.flac` |
| 12 | All I Need | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 11:45 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__01_All_I_Need.flac` |
| 13 | Electric Avenue | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 13:53 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__02_Electric_Avenue.flac` |
| 14 | Doc Brown | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 08:52 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__03_Doc_Brown.flac` |
| 15 | Madalena | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 17:11 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__05_Madalena.flac` |
| 16 | Animal | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 22:33 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__07_Animal.flac` |
| 17 | Borne | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 17:10 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__08_Borne.flac` |
| 18 | Into The Myst | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 16:01 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__09_Into_The_Myst.flac` |
| 19 | Wysteria Lane | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 10:39 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__11_Wysteria_Lane.flac` |
| 20 | Dripfield | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 17:34 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__12_Dripfield.flac` |
| 21 | Turn On Your Love Light | 2026-04-19 | St. Augustine Amphitheatre, St. Augustine, FL | 10:36 | 96 kHz / 24-bit | `2026-04-19__St_Augustine__13_Turn_On_Your_Love_Light.flac` |
| 22 | Red Bird | 2026-06-16 | The Dome, Virginia Beach, VA | 19:52 | 96 kHz / 24-bit | `2026-06-16__Virginia_Beach__11_Red_Bird.flac` |
| 23 | Everything Must Go | 2026-06-24 | Firefly Distillery, North Charleston, SC | 18:07 | 96 kHz / 24-bit | `2026-06-24__Charleston__08_Everything_Must_Go.flac` |
| 24 | Thatch | 2026-06-24 | Firefly Distillery, North Charleston, SC | 27:07 | 96 kHz / 24-bit | `2026-06-24__Charleston__09_Thatch.flac` |
| 25 | Arcadia | 2026-06-28 | Merriweather Post Pavilion, Columbia, MD | 27:20 | 96 kHz / 24-bit | `2026-06-28__Merriweather__04_Arcadia.flac` |
| 26 | Madhuvan | 2026-08-27 | Red Rocks Amphitheater, Morrison, CO | 26:39 | 96 kHz / 24-bit | `2026-08-27__Red_Rocks__09_Madhuvan.flac` |
| 27 | Bear | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 12:19 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__01_Bear.flac` |
| 28 | SOS | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 21:32 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__02_SOS.flac` |
| 29 | Hot Love & The Lazy Poet | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 17:39 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__05_Hot_Love_The_Lazy_Poet.flac` |
| 30 | Good Times - End Times | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 14:26 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__08_Good_Times_End_Times.flac` |
| 31 | Hot Tea | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 16:46 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__09_Hot_Tea.flac` |
| 32 | Dripfield | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 29:21 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__10_Dripfield.flac` |
| 33 | Good2b | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 15:52 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__11_Good2b.flac` |
| 34 | Burn The Witch | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 08:42 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__12_Burn_The_Witch.flac` |
| 35 | Tumble | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 09:52 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__13_Tumble.flac` |
| 36 | Can't Get You Out Of My Head | 2026-08-28 | Red Rocks Amphitheater, Morrison, CO | 13:10 | 96 kHz / 24-bit | `2026-08-28__Red_Rocks__14_Can_t_Get_You_Out_Of_My_Head.flac` |
| 37 | Switchin' | 2026-11-11 | The Truth, Nashville, TN | 08:09 | 96 kHz / 24-bit | `2026-11-11__Nashville__02_Switchin.flac` |
| 38 | Your Direction | 2026-11-11 | The Truth, Nashville, TN | 25:35 | 96 kHz / 24-bit | `2026-11-11__Nashville__03_Your_Direction.flac` |
| 39 | Dustin Hoffman | 2026-11-11 | The Truth, Nashville, TN | 20:48 | 96 kHz / 24-bit | `2026-11-11__Nashville__06_Dustin_Hoffman.flac` |
| 40 | Big Modern! | 2026-11-11 | The Truth, Nashville, TN | 18:47 | 96 kHz / 24-bit | `2026-11-11__Nashville__08_Big_Modern.flac` |
| 41 | Drive | 2026-11-11 | The Truth, Nashville, TN | 18:30 | 96 kHz / 24-bit | `2026-11-11__Nashville__09_Drive.flac` |
| 42 | Running Up That Hill | 2026-11-11 | The Truth, Nashville, TN | 12:16 | 96 kHz / 24-bit | `2026-11-11__Nashville__10_Running_Up_That_Hill.flac` |
| 43 | Rosewood Heart | 2026-11-11 | The Truth, Nashville, TN | 23:02 | 96 kHz / 24-bit | `2026-11-11__Nashville__11_Rosewood_Heart.flac` |
| 44 | 726 | 2026-11-11 | The Truth, Nashville, TN | 08:23 | 96 kHz / 24-bit | `2026-11-11__Nashville__12_726.flac` |
| 45 | Big Modern! | 2026-11-11 | The Truth, Nashville, TN | 13:35 | 96 kHz / 24-bit | `2026-11-11__Nashville__13_Big_Modern.flac` |
| 46 | How It Ends | 2026-11-11 | The Truth, Nashville, TN | 13:42 | 96 kHz / 24-bit | `2026-11-11__Nashville__14_How_It_Ends.flac` |
