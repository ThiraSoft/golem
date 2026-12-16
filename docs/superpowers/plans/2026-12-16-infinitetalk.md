# InfiniteTalk dans golem — plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** une image et une voix de n'importe quelle longueur donnent une seule vidéo où le personnage parle, la bouche suivant la voix, rendue par golem en Vulkan (sans ComfyUI).

**Architecture:** InfiniteTalk (MeiGen) est Wan 2.1 I2V 14B 480p plus des modules audio : wav2vec2 (chinois, base) donne 12 couches de features par image vidéo (25 i/s), une projection les réduit à 32 jetons de 768 par image latente, et chaque bloc du DiT ajoute une attention croisée de chaque image latente vers ses 32 jetons. La vidéo se fait par fenêtres de 81 images ; chaque fenêtre repart des 9 dernières images de la précédente. golem a déjà le DiT Wan 14B, le VAE Wan 2.1, umt5, l'échantillonneur et la reprise d'un clip (`wan.Request.Context`) : on y ajoute wav2vec2 (CPU, Go), la projection audio (CPU, Go), l'attention audio dans le DiT (Vulkan) et la boucle.

**Tech Stack:** Go, Vulkan (`golem/vk`), safetensors ; la référence en Python : ComfyUI + ComfyUI-WanVideoWrapper (Kijai) sur le CPU.

**Spec :** pas de document séparé. La référence fait foi : `ComfyUI/custom_nodes/ComfyUI-WanVideoWrapper` (commit a7439db), son exemple `example_workflows/wanvideo_2_1_14B_I2V_InfiniteTalk_example_03.json`, et le workflow API qu'on en a tiré : `/mnt/data/krea2-mobile/nova-avatar/infinitetalk_workflow.py`. Le pourquoi : les stories TikTok de Nova (legumemusic), une Nova assise qui parle toute la story, la bouche juste (voir la mémoire `nova-avatar`).

## Global Constraints

- Machine : RX 9070 XT 16 Go (Vulkan, RADV), 31 Go de RAM. ComfyUI est instable ici et n'est utilisé que pour enregistrer les références, sur le CPU.
- Fichiers des modèles (déjà téléchargés, sous `/mnt/data/dev/ComfyUI/models/`) :
  - `diffusion_models/WanVideo/Wan2_1-I2V-14B-480P_fp8_e4m3fn.safetensors` (Kijai, fp8 sans `scale_weight` : échelle 1)
  - `diffusion_models/WanVideo/InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors` (451 tenseurs : `audio_proj.*` en F32, et par bloc `norm_x.{weight,bias}`, `audio_cross_attn.{q_linear,kv_linear,proj}.{weight (F8_E4M3), bias, scale_weight}`)
  - `wav2vec2/wav2vec2-chinese-base_fp16.safetensors` (TencentGameMate/chinese-wav2vec2-base)
  - `loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors`
  - `vae/wan_2.1_vae.safetensors` et `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`, ceux que golem lit déjà
- Réglages de l'exemple, gardés comme défauts : fenêtre 81 images, 9 images de reprise, 25 i/s, 6 étapes, CFG 1, shift 11, LoRA lightx2v à 1, `audio_scale` 1, `audio_cfg_scale` 1, `normalize_loudness` (−23 LUFS), pas de clip vision, pas de séparation de voix, pas de colormatch.
- Échantillonneur : l'exemple utilise `dpm++_sde` ; golem et la référence utilisent `euler` (dans la liste du wrapper), sur le même shift. `dpm++_sde` vient plus tard si la qualité l'exige.
- Jamais de test sur la carte pendant qu'un autre processus la tient (golem de krea2-mobile, golem de legumemusic sur 8080, Qwen dans Gladyss) : vérifier `pgrep -af golem-server` et `rocm-smi --showmemuse` avant (mémoire `gpu-verifier-avant-test`).
- Le wrapper a été corrigé localement pour transformers 5.27 : `multitalk/wav2vec2.py` parcourt à la main les couches de l'encodeur quand `hidden_states` vaut `None` (deux endroits). Les références doivent être enregistrées avec cette version corrigée.
- Le style du dépôt : commentaires en anglais, phrases complètes, tests à côté du code, références dans `ref/<nom>/` et `testdata/<nom>` (lien vers `/mnt/data/golem-testdata/<nom>`).

## Review Focus

1. Une voix plus courte qu'une fenêtre (une réplique de 2 s) : une seule fenêtre, la vidéo coupée à la durée de la voix (test dans la tâche 5).
2. La dernière fenêtre dépasse la voix : les features audio au-delà de la fin sont celles de `encoded_silence.safetensors` du wrapper, pas la dernière image répétée (test dans la tâche 3).
3. Une voix en 24 kHz ou en stéréo (ce que sort Gladyss) : ramenée à 16 kHz mono avant wav2vec2 (test dans la tâche 6).
4. Une taille non carrée ou trop grande pour la carte (480 × 848, 640 × 640) : refusée avec un message clair si la fenêtre dépasse `MaxTokens`, comme `wan.Pipeline` le fait déjà (test dans la tâche 5).
5. Une voix longue (45 s, 1125 images) : les images ne s'accumulent pas toutes en RAM en float32. Chaque fenêtre est écrite dans le MP4 au fil de l'eau (test dans la tâche 6).

---

### Task 1: Les références

**Files:**
- Create: `ref/infinitetalk/dump.py`, `ref/infinitetalk/README.md`
- Create: `testdata/infinitetalk` → lien vers `/mnt/data/golem-testdata/infinitetalk`
- Create: `assets/nova-voice-3s.wav` (3 s de `/mnt/data/dev/legumemusic/out/story-nova-2412.mp4`, 16 kHz mono)

**Interfaces:**
- Produces : des fichiers `.npy` (float32) lus par `loadFixtures` comme `ref/wan` le fait déjà :
  - `audio/pcm` (après normalisation à −23 LUFS), `audio/hidden` [frames, 12, 768] (les `hidden_states[1:]` de wav2vec2 interpolés à 25 i/s)
  - `proj/window0` [1, 81→fenêtre, 5, 12, 768] (les indices centrés −2…2), `proj/out` [T_lat, 32, 768]
  - `dit/x`, `dit/t`, `dit/audio`, `dit/out` : un appel du DiT avec l'audio
  - `loop/latent_w0`, `loop/latent_w1`, `loop/frames` : deux fenêtres complètes

- [ ] **Step 1 :** `dump.py` sur le modèle de `ref/wan/dump.py` : le wrapper chargé dans le processus, `--cpu`, float32, une étape par processus (`audio`, `proj`, `dit`, `loop`), chacune sous `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=8G`.
- [ ] **Step 2 :** une configuration minuscule pour que le CPU suive : 96 × 64, fenêtre de 9 images, 5 images de reprise, 2 étapes, seed 7, image `assets/krea2-golem.jpg`, voix `assets/nova-voice-3s.wav` (deux fenêtres au moins).
- [ ] **Step 3 :** lancer les quatre étapes. Attendu : les fichiers ci-dessus, et le README qui donne les commandes et les tailles, comme `ref/wan/README.md`.
- [ ] **Step 4 :** commit `ref: InfiniteTalk recorded through Kijai's wrapper on the CPU`.

### Task 2: wav2vec2 en Go

**Files:**
- Create: `wav2vec2/model.go`, `wav2vec2/loudness.go`, `wav2vec2/model_test.go`

**Interfaces:**
- Produces :
  - `func Open(path string) (*Model, error)` (safetensors fp16, gardé en float32 sur le CPU)
  - `func NormalizeLoudness(pcm []float32, rate int, lufs float64) []float32` (ITU-R BS.1770, comme `pyloudnorm.Meter(...).integrated_loudness` puis `normalize.loudness`)
  - `func (m *Model) Features(pcm16k []float32, frames int) [][]float32` : pour chaque image vidéo, les 12 couches concaténées (12 × 768). Les features de convolution sont interpolées linéairement (`align_corners=True`) à `frames` positions avant la projection et l'encodeur, comme `linear_interpolation` du wrapper.

- [ ] **Step 1 :** `TestLoudnessMatchesPyloudnorm` : `NormalizeLoudness` sur la voix brute contre `audio/pcm`, écart RMS < 1e-4.
- [ ] **Step 2 :** `TestFeaturesMatchWrapper` : `Features(audio/pcm, n)` contre `audio/hidden`, écart RMS relatif < 1e-3 par couche.
- [ ] **Step 3 :** implémenter. L'encodeur est celui de transformers 5.27 (`Wav2Vec2Encoder`, `do_stable_layer_norm` faux) : `pos_conv_embed` (convolution groupée, 128 de noyau, 16 groupes, `weight_norm`), `layer_norm`, puis 12 couches post-norm. Le CPU suffit : 95 M de paramètres pour 1 s de calcul par minute de voix.
- [ ] **Step 4 :** `go test ./wav2vec2/` passe. Commit `wav2vec2: the chinese base model in Go, for InfiniteTalk's audio`.

### Task 3: Les fenêtres audio et la projection

**Files:**
- Create: `wan/talkaudio.go`, `wan/talkaudio_test.go`
- Copy: `ComfyUI-WanVideoWrapper/multitalk/encoded_silence.safetensors` → `wan/encoded_silence.safetensors` (embarqué avec `//go:embed`)

**Interfaces:**
- Consumes : `wav2vec2.Model.Features`
- Produces :
  - `type AudioProj struct` chargé depuis le fichier InfiniteTalk (`audio_proj.proj1`, `proj1_vf`, `proj2`, `proj3`, `norm`), `func OpenAudioProj(path string) (*AudioProj, error)`
  - `func audioWindow(emb [][]float32, start, frames int) [][5][]float32` : pour chaque image de la fenêtre, les features aux indices `i−2 … i+2`, bornés à la dernière image disponible ; au-delà de la fin de la voix, `encoded_silence` (multitalk_loop.py, l. 99 et 194-196)
  - `func (a *AudioProj) Tokens(win [][5][]float32) []float32` : [T_lat, 32, 768]. La 1re image latente prend la fenêtre de l'image 0 (5 × 12 × 768 = 46080 → `proj1`). Chaque image latente suivante, faite de 4 images, prend `[:3]` de la première, l'indice central des deux du milieu et `[2:]` de la dernière, soit 8 × 12 × 768 = 73728 → `proj1_vf` (model.py l. 2926-2937). Puis ReLU, `proj2`, ReLU, `proj3` → 32 × 768, `LayerNorm`.

- [ ] **Step 1 :** `TestAudioWindowPadsWithSilence` : une fenêtre qui dépasse la voix de 4 images, et les 4 dernières lignes égales à `encoded_silence`.
- [ ] **Step 2 :** `TestAudioProjMatchesWrapper` : `Tokens(audioWindow(audio/hidden, 0, 9))` contre `proj/out`, RMS relatif < 1e-4.
- [ ] **Step 3 :** implémenter (en float32 sur le CPU, les matrices font 512 × 73728 au plus).
- [ ] **Step 4 :** tests verts, commit `wan: InfiniteTalk's audio windows and projection`.

### Task 4: Wan 2.1 I2V et l'attention audio dans le DiT

**Files:**
- Modify: `wan/dit.go` (chargement, bloc), `wan/machine.go` (les passes Vulkan du bloc)
- Create: `wan/talkdit_test.go`

**Interfaces:**
- Consumes : `AudioProj.Tokens` (les jetons [T_lat, 32, 768])
- Produces :
  - `func OpenTalkDiT(d *vk.Device, base, talk string, maxTokens int, reserve uint64, loraRank int) (*DiT, error)` : le DiT Wan 2.1 I2V (un seul expert, 36 canaux d'entrée comme Wan 2.2, pas de `img_emb` ni de `k_img`, qu'on ignore) plus, par bloc, `norm_x` (LayerNorm avec poids et biais) et `audio_cross_attn` (q 5120 → 5120, kv 768 → 10240, proj 5120 → 5120, fp8 avec `scale_weight`)
  - un champ `Audio []float32` dans l'appel du DiT ; vide, le bloc est celui de Wan sans changement
- Dans le bloc, juste après `x += cross_attn(norm3(x), context)` et avant le FFN (model.py l. 1331-1350) : `x += audio_scale · proj(attn(q_linear(norm_x(x)) par image latente, kv_linear(jetons de cette image)))`. 40 têtes de 128, sans RoPE ni norme q/k. Chaque image latente (h·w jetons) ne voit que ses 32 jetons audio.

- [ ] **Step 1 :** `TestTalkDiTMatchesWrapper` : un appel sur `dit/x`, `dit/t`, `dit/audio` (avec le texte et la LoRA comme dans la référence) contre `dit/out`, RMS relatif < 2e-2 (la tolérance des tests Wan existants sur la carte).
- [ ] **Step 2 :** `TestTalkDiTWithoutAudioIsWan` : `Audio` vide donne exactement la sortie du chemin Wan existant.
- [ ] **Step 3 :** implémenter. L'attention par image latente réutilise le noyau d'attention croisée existant, en lot : `T_lat` requêtes de h·w jetons contre `T_lat` × 32 clés. Les poids audio (2,7 Go en fp8) suivent le même chargement par blocs que le reste du DiT.
- [ ] **Step 4 :** tests verts (sur la carte, après la vérification des Global Constraints). Commit `wan: Wan 2.1 I2V with InfiniteTalk's audio cross-attention`.

### Task 5: La boucle InfiniteTalk

**Files:**
- Create: `wan/talk.go`, `wan/talk_test.go`

**Interfaces:**
- Consumes : `OpenTalkDiT`, `audioWindow`, `AudioProj.Tokens`, `wav2vec2.Model.Features`, le VAE et l'encodeur de texte de `Pipeline`
- Produces :
  - `type TalkRequest struct { Image image.Image; Voice []float32 /* 16 kHz mono */; Prompt, Negative string; Width, Height, Window, Motion, Steps int; Shift, AudioScale float32; Seed uint64 }` (défauts : 81, 9, 6, 11, 1)
  - `func (p *Pipeline) Talk(r TalkRequest, frame func(*image.NRGBA) error, progress func(stage string, done, total int)) error` : les images sortent une à une dans `frame`, à 25 i/s, et la vidéo fait exactement `ceil(durée × 25)` images.
- L'algorithme (multitalk_loop.py, mode `infinitetalk`) :
  1. `frames = durée × 25` ; `start = 0`, `motion = 1`.
  2. Pour chaque fenêtre : condition = l'image de départ à la première fenêtre, sinon les `Motion` dernières images décodées. `y` = VAE([condition sur 1 image, zéros sur Window − 1]) ; le masque vaut 1 sur la 1re image latente seulement. `motionLatent` = VAE(condition).
  3. Bruit de la seed sur toute la fenêtre. À chaque étape, avant le DiT et après la mise à jour Euler, les `1 + (motion − 1)/4` premières images latentes sont remplacées par `motionLatent`.
  4. Décodage. On garde toute la fenêtre la première fois, ensuite les images après les `Motion` premières. Puis `start += Window − Motion`, `motion = Motion`, et arrêt quand `start + Window` dépasse `frames`.

- [ ] **Step 1 :** `TestTalkMatchesWrapper` : la config de la tâche 1 (96 × 64, fenêtre 9, reprise 5, 2 étapes, seed 7) contre `loop/latent_w0`, `loop/latent_w1` (RMS relatif < 3e-2) et `loop/frames` (PSNR > 30 dB).
- [ ] **Step 2 :** `TestTalkShortVoiceIsOneWindow` : 1,2 s de voix, une seule fenêtre, et exactement 30 images.
- [ ] **Step 3 :** `TestTalkRefusesTooLarge` : une fenêtre au-delà de `MaxTokens` est refusée par une erreur qui donne la taille maximale, sans charger le modèle.
- [ ] **Step 4 :** implémenter, puis tests verts et commit `wan: InfiniteTalk, a talking video over the whole voice`.

### Task 6: La route de golem-server

**Files:**
- Create: `cmd/golem-server/talk.go`, `cmd/golem-server/talk_test.go`
- Modify: `cmd/golem-server/main.go` (le drapeau `-talk <dossier ComfyUI>`, comme `-wan`)

**Interfaces:**
- Produces : `POST /v1/videos/talk` avec `{"image": base64, "audio": base64 (WAV, n'importe quel taux, mono ou stéréo), "prompt", "negative_prompt", "size": "640x640", "seed", "steps", "audio_scale", "stream"}`. La réponse est un MP4 (h264, 25 i/s) avec la voix mêlée, et en flux les mêmes événements de progression que `/v1/videos/generations`.

- [ ] **Step 1 :** `TestTalkRequestResamplesTheVoice` : un WAV 24 kHz stéréo devient 16 kHz mono de la bonne durée.
- [ ] **Step 2 :** `TestTalkStreamsFramesToTheEncoder` : avec un faux `Talk` de 1125 images, le serveur ne garde jamais plus d'une fenêtre d'images en mémoire (compter les images vivantes dans le faux).
- [ ] **Step 3 :** implémenter (ré-échantillonnage linéaire, encodage par le même chemin MP4 que `videos.go`, voix ajoutée avec ffmpeg comme legumemusic).
- [ ] **Step 4 :** tests verts, commit `golem-server: /v1/videos/talk, InfiniteTalk`.

### Task 7: L'essai réel sur Nova

**Files:**
- Create: `/mnt/data/krea2-mobile/nova-avatar/story_talk.sh` (hors du dépôt golem)

- [ ] **Step 1 :** la carte libre (Global Constraints), un `golem-server -talk /mnt/data/dev/ComfyUI` lancé à la main.
- [ ] **Step 2 :** `story_talk.sh story.mp4 image.png out.mp4` extrait la voix de la story, appelle `/v1/videos/talk` en 640 × 640, puis pose le résultat en carré au-dessus des sous-titres et du fond de la story, comme `story_square.sh`.
- [ ] **Step 3 :** lancer sur `/mnt/data/dev/legumemusic/out/story-nova-2412.mp4` (« L'enjeu de la chair », 44,5 s) avec `/mnt/data/krea2-mobile/kebabien/krea2_20261216-134350.497_3263026056.png`. Attendu : une vidéo de 44,5 s, la bouche fermée pendant les silences. Noter le temps de rendu (estimation : 12 à 15 min).
- [ ] **Step 4 :** montrer la vidéo à Ricardo. Commit des réglages retenus (README de `ref/infinitetalk` et défauts de `TalkRequest`).
