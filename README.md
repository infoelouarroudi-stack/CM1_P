Parfait ! Voici le **résumé complet du cours 5 - Neural Prior**  :[1]

***

# 📚 RÉSUMÉ COMPLET - NEURAL PRIOR (Deep Image Prior)

## 🎯 PARTIE 1 : PROBLÈMES INVERSES

### 1.1 Définition

**Problème inverse**  : Récupérer un **signal** à partir d'un ensemble de **mesures/observations**[1]

**Formulation mathématique** :
\[
\text{Trouver } u \text{ (signal/image/fonction) sachant les mesures } v
\]
\[
F(u) = v
\]

Où \( F \) = modèle de l'opérateur de mesure[1]

***

**Exemples**  :[1]
- **IRM** : Récupérer image 3D à partir de mesures magnétiques
- **Débruitage** : Image propre à partir d'image bruitée
- **Super-résolution** : Haute résolution à partir de basse résolution
- **Inpainting** : Image complète à partir d'image avec zones manquantes
- **Compression JPEG** : Image sans artefacts à partir d'image compressée

***

### 1.2 Problème Classique

**On connaît** : Version **dégradée** d'une image[1]

**On veut** : Récupérer l'image **originale**

**Défi** : Problème **mal posé** (plusieurs solutions possibles)

***

## 🧠 PARTIE 2 : DEEP IMAGE PRIOR (RÉVOLUTION)

### 2.1 Approches Classiques

**Approche ML traditionnelle**  :[1]
```
1. Collecter BEAUCOUP d'exemples (images dégradées + images propres)
2. Entraîner un réseau à apprendre la transformation inverse
3. Appliquer le réseau entraîné sur nouvelles images
```

**Problème** :
- Besoin de **milliers/millions** d'exemples
- Le réseau apprend des **statistiques du dataset**
- Pas de généralisation hors distribution

***

### 2.2 Deep Image Prior : L'Idée Révolutionnaire

**"Deep Image Prior" (Ulyanov et al., 2018)**[1]

**Découverte clé** :
> "Pas besoin d'apprendre toutes les statistiques à partir de bases de données. **Beaucoup est capturé par la STRUCTURE du réseau convolutif génératif lui-même**."

**Principe**  :[1]
- La **structure du réseau** (architecture CNN) encode déjà une connaissance sur les images naturelles
- **Pas besoin d'entraînement sur un dataset** !
- On optimise le réseau sur **UNE SEULE image** (celle qu'on veut restaurer)

***

### 2.3 Générateur Profond

**Définition**  :[1]

Un réseau paramétré par \( \theta \) qui transforme un **vecteur de bruit** \( z \) en une image \( x \) :
\[
x = f_\theta(z)
\]

***

**Approche Deep Learning classique**  :[1]
```
Connaissance sur la distribution p(x) est encodée dans θ
θ doit être optimisé sur une BASE DE DONNÉES
```

***

**Approche Deep Image Prior**  :[1]
```
Une quantité SIGNIFICATIVE d'information est encodée dans la STRUCTURE du réseau
MÊME SANS entraîner ses paramètres !
```

***

### 2.4 Formulation Énergétique

**Problème inverse classique**  :[1]

\( x_0 \) est observée (image dégradée), on veut trouver \( x \) proche de \( x_0 \) mais **meilleure** :

\[
x^* = \arg\min_x E(x, x_0) + R(x)
\]

Où :
- \( E(x, x_0) \) : **Énergie** (ex: \( \|x - x_0\|^2 \))
- \( R(x) \) : **Régularisation** (ex: \( \|x\|^2 \), \( TV(x) \) = Total Variation)

***

**Deep Prior = Régulariseur**  :[1]

Au lieu d'optimiser \( x \) directement, on optimise \( \theta \) :

\[
\theta^* = \arg\min_\theta E(f_\theta(z), x_0)
\]

Puis :
\[
x^* = f_{\theta^*}(z)
\]

**Interprétation** : La **structure du réseau** \( f_\theta \) agit comme un régulariseur implicite !

***

### 2.5 Principe Visuel

**Processus itératif**  :[1]

```
Itération 0 :
    z (bruit aléatoire fixe) → f_θ₀(z) → x₀
    E(f_θ₀(z), x_observed) → Gradient → Mettre à jour θ₀

Itération 1 :
    z (MÊME bruit) → f_θ₁(z) → x₁
    E(f_θ₁(z), x_observed) → Gradient → Mettre à jour θ₁

Itération 2 :
    z (MÊME bruit) → f_θ₂(z) → x₂
    ...

Résultat : x* = f_θ*(z)
```

**Points clés**  :[1]
1. \( z \) est **FIXE** (ne change jamais)
2. On optimise **θ** (les poids du réseau)
3. Pas de dataset nécessaire !

***

## 🎨 PARTIE 3 : APPLICATIONS DU DEEP IMAGE PRIOR

### 3.1 Super-Résolution

**Problème**  : Image basse résolution → Haute résolution[1]

**Comparaison** :

| Méthode | Entraînement ? | Qualité |
|---------|---------------|---------|
| **Bicubic** (interpolation) | Non | Floue ❌ |
| **SRResNet** (CNN classique) | Oui (dataset) | Bonne mais artefacts |
| **Deep Image Prior** | **Non** ✅ | Comparable à SRResNet ! |

**Résultat**  : Deep Prior sans entraînement ≈ Réseau entraîné sur dataset massif ![1]

***

### 3.2 Débruitage (Denoising)

**Problème** : Image bruitée → Image propre

**Setup**  :[1]
```
x_observed = x_clean + noise

Optimiser : θ* = argmin_θ ||f_θ(z) - x_observed||²
```

**Résultats**  :[1]

| Méthode | Type | Performance |
|---------|------|-------------|
| **NLM** (Non-Local Means) | Classique | Bon |
| **CBM3D** | État de l'art classique | Très bon |
| **Deep Image Prior** | Deep Learning (sans dataset) | **Comparable** ✅ |

**Images visuelles**  :[1]
- Ground Truth (GT) : Image originale
- Input : Image bruitée
- Ours (Deep Prior) : Comparable aux méthodes classiques

***

### 3.3 Inpainting (Remplissage de Zones Manquantes)

**Problème**  : Compléter les parties manquantes d'une image[1]

**Setup** :
```
x_observed = masque × x_clean

Optimiser : θ* = argmin_θ ||masque × f_θ(z) - x_observed||²
```

**Résultat**  : Deep Prior reconstruit les zones manquantes de façon **cohérente**[1]

**Inpainting complexe**  :[1]

Différentes architectures testées :
- **Encoder-decoder, depth=6** : Meilleure reconstruction
- **Encoder-decoder, depth=4** : Bonne
- **Encoder-decoder, depth=2** : Moins détaillée
- **ResNet, depth=8** : Artefacts
- **U-Net, depth=5** : Excellente ✅

**Conclusion** : **U-Net** est la meilleure architecture pour inpainting[1]

***

### 3.4 Suppression d'Artefacts JPEG

**Problème**  : Image compressée avec artefacts de blocs → Image sans artefacts[1]

**Setup** :
```
x_observed = JPEG_compression(x_clean)

Optimiser : θ* = argmin_θ ||JPEG_model(f_θ(z)) - x_observed||²
```

**Résultat** : Suppression efficace des artefacts de compression

***

**⚠️ ATTENTION : Arrêter avant l'overfitting !**[1]

**Problème** :
```
Si on continue trop longtemps l'optimisation :
    Le réseau va "mémoriser" le bruit et les artefacts !
```

**Solution** : **Early stopping**
- Surveiller la qualité de reconstruction
- Arrêter quand l'image commence à sur-fitter

***

## 🏗️ PARTIE 4 : ARCHITECTURES

### 4.1 Encoder-Decoder avec Skip Connections

**Architecture recommandée**  (pour les TPs) :[1]

```
INPUT : z (bruit aléatoire, ex: 32×32×32)
    ↓
ENCODER :
    Conv + ReLU (64 channels)
    Conv + ReLU (128 channels)
    MaxPool / Stride 2
    Conv + ReLU (256 channels)
    Conv + ReLU (512 channels)
    MaxPool / Stride 2
    ↓
BOTTLENECK (espace latent)
    ↓
DECODER :
    UpConv / Upsample + Conv (256 channels) ←─┐ Skip 1
    Conv + ReLU                              │
    UpConv / Upsample + Conv (128 channels) ←┼─┘ Skip 2
    Conv + ReLU                              │
    Conv 3×3 → OUTPUT (3 channels RGB)       │
                                             │
    Skip connections depuis encoder ─────────┘
```

**2 Skip Connections**  : Préservent les détails spatiaux[1]

***

### 4.2 Paramètres des Couches de Convolution

**Rappel des paramètres**  :[1]

**1. Kernel size** : Taille du noyau de convolution
```
3×3 : Petite localité
5×5 : Moyenne localité
7×7 : Grande localité
```

**2. Padding** : Augmente la taille de l'entrée
```
Padding=0 : Valid (réduction)
Padding=1 : Same (taille maintenue pour kernel 3×3)
```

**3. Dilation** : Agrège des valeurs tous les n pixels
```
Dilation=1 : Convolution normale
Dilation=2 : Saute 1 pixel (élargit le champ réceptif)
```

**4. Stride** : Pas de la convolution
```
Stride=1 : Chaque pixel
Stride=2 : Un pixel sur deux (réduction par 2)
```

**Visualisation** : https://ezyang.github.io/convolution-visualizer/index.html[1]

***

## 🔬 PARTIE 5 : TRAVAUX PRATIQUES

### 5.1 Objectifs du TP

**TP : Entraîner votre propre réseau Deep Prior**[1]

**Architecture** :
- Encoder-decoder avec **2 skip connections**

**Applications**  :[1]
1. **Reconstruction simple** : Optimiser le réseau pour reconstruire une image
2. **Débruitage** : Enlever le bruit d'une image
3. **Inpainting** : Compléter les zones manquantes

***

### 5.2 Application 1 : Reconstruction d'Image

**Setup** :
```python
# Image cible
x_target = load_image("photo.jpg")  # 256×256×3

# Bruit fixe
z = torch.randn(1, 32, 256, 256).cuda()  # NE CHANGE JAMAIS

# Réseau
model = EncoderDecoder(input_channels=32, output_channels=3)

# Loss
loss = MSE(model(z), x_target)

# Optimisation (seulement θ, pas z !)
optimizer = Adam(model.parameters(), lr=0.01)

for iteration in range(5000):
    optimizer.zero_grad()
    output = model(z)
    loss = MSE(output, x_target)
    loss.backward()
    optimizer.step()
    
    # Early stopping si nécessaire
    if loss < threshold:
        break
```

**Résultat attendu** : Le réseau reconstruit parfaitement l'image

***

### 5.3 Application 2 : Débruitage

**Setup** :
```python
# Image bruitée
x_noisy = x_clean + torch.randn_like(x_clean) * 0.1

# Bruit fixe
z = torch.randn(1, 32, 256, 256).cuda()

# Optimisation
for iteration in range(2000):  # MOINS d'itérations !
    output = model(z)
    loss = MSE(output, x_noisy)
    loss.backward()
    optimizer.step()
    
    # IMPORTANT : Arrêter AVANT overfitting
    if iteration % 100 == 0:
        # Vérifier qualité visuellement
        # Arrêter si le bruit commence à apparaître
```

**Astuce**  : Le réseau apprend d'abord les **structures** (images naturelles), puis le **bruit** → Arrêter tôt ![1]

***

### 5.4 Application 3 : Inpainting

**Setup** :
```python
# Image avec masque
x_observed = x_clean * mask  # mask = 0 dans zones manquantes

# Loss SEULEMENT sur zones connues
for iteration in range(5000):
    output = model(z)
    loss = MSE(output * mask, x_observed)  # × mask !
    loss.backward()
    optimizer.step()
```

**Résultat** : Les zones manquantes sont remplies de façon cohérente avec le contexte

***

## 💡 PARTIE 6 : POURQUOI ÇA MARCHE ?

### 6.1 Le Biais Inductif des CNN

**Intuition**  :[1]

Les CNN ont un **biais inductif** favorable aux images naturelles :

1. **Localité** : Les convolutions privilégient les corrélations locales
   ```
   Les pixels voisins dans une image naturelle sont corrélés
   ```

2. **Invariance par translation** : Poids partagés
   ```
   Un motif (ex: contour) est similaire partout dans l'image
   ```

3. **Hiérarchie** : Couches successives
   ```
   Bas niveau : bords, textures
   Haut niveau : formes, objets
   ```

4. **Lissage** : Pooling et stride
   ```
   Images naturelles sont lisses (pas de bruit haute fréquence)
   ```

**Résultat** : Le réseau "préfère" générer des images naturelles plutôt que du bruit !

***

### 6.2 Comparaison : Structure vs Bruit

**Vitesse d'apprentissage**  :[1]

```
Itérations 0-500 : Le réseau apprend les STRUCTURES
    - Contours
    - Formes globales
    - Textures cohérentes
    
Itérations 500-2000 : Le réseau continue d'affiner

Itérations 2000+ : Le réseau commence à mémoriser le BRUIT
    - Artefacts
    - Détails aléatoires
```

**Pourquoi ?**
- Les **structures** sont **simples** à représenter avec des convolutions
- Le **bruit** est **complexe** (haute fréquence) → prend plus de temps

**Stratégie** : Arrêter avant que le bruit soit appris !

***

## 🎯 PARTIE 7 : QUESTIONS TYPES EXAMEN

### Question 1 : Qu'est-ce qu'un problème inverse et donnez des exemples

**Réponse**  :[1]

**Définition** : Récupérer un signal \( u \) à partir de mesures \( v \) où \( F(u) = v \)

**Exemples** :
1. **IRM** : Reconstruire image 3D à partir de signaux magnétiques
2. **Débruitage** : Image propre à partir d'image bruitée
   ```
   v = u + bruit  →  trouver u
   ```
3. **Super-résolution** : Haute résolution à partir de basse résolution
   ```
   v = Downsampling(u)  →  trouver u
   ```
4. **Inpainting** : Compléter zones manquantes
   ```
   v = masque × u  →  trouver u
   ```

**Difficulté** : Problème **mal posé** (plusieurs solutions possibles) → Besoin de régularisation

***

### Question 2 : Quelle est la différence entre Deep Learning classique et Deep Image Prior ?

**Réponse**  :[1]

| Aspect | Deep Learning classique | Deep Image Prior |
|--------|------------------------|------------------|
| **Dataset** | Besoin de millions d'exemples | **Une seule image** ✅ |
| **Entraînement** | Optimise θ sur dataset | Optimise θ sur **UNE** image |
| **Connaissance** | Apprise du dataset | Encodée dans la **structure** du réseau |
| **Généralisation** | À toutes images du dataset | À l'image courante |
| **Temps** | Entraînement long (jours) | Optimisation rapide (minutes) |

**Découverte clé de Deep Image Prior**  :[1]
> La **structure CNN** elle-même encode une connaissance sur les images naturelles, SANS entraînement !

***

### Question 3 : Pourquoi faut-il arrêter l'optimisation avant overfitting dans Deep Image Prior ?

**Réponse**  :[1]

**Problème** : Si on optimise trop longtemps, le réseau va **mémoriser le bruit** !

**Processus** :
```
Itérations 0-500 : Apprend STRUCTURES (facile pour CNN)
    → Contours, formes, textures cohérentes

Itérations 500-2000 : Affine la reconstruction

Itérations 2000+ : Commence à apprendre le BRUIT (difficile)
    → Artefacts, détails aléatoires
```

**Pourquoi structures en premier ?**
- Les structures sont **basse fréquence** → simples pour CNN
- Le bruit est **haute fréquence** → complexe, prend plus de temps

**Solution : Early Stopping**[1]
- Surveiller visuellement la qualité
- Arrêter quand l'image commence à montrer du bruit

**Exemple débruitage** :
```
Optimal : ~1500 itérations
Trop tôt (<1000) : Image encore bruitée
Trop tard (>3000) : Le bruit réapparaît !
```

***

### Question 4 : Expliquez la formulation énergétique du Deep Image Prior

**Réponse**  :[1]

**Problème inverse classique** :
\[
x^* = \arg\min_x E(x, x_0) + R(x)
\]

Où :
- \( E(x, x_0) = \|x - x_0\|^2 \) : Fidélité aux observations
- \( R(x) \) : Régularisation (ex: Total Variation, norme L2)

**Deep Image Prior** :

Au lieu d'optimiser \( x \) directement, on paramétrise \( x = f_\theta(z) \) :

\[
\theta^* = \arg\min_\theta E(f_\theta(z), x_0)
\]

**Avantages** :
1. La **structure** du réseau \( f_\theta \) agit comme régulariseur implicite
2. Pas besoin de définir manuellement \( R(x) \)
3. Le réseau privilégie naturellement les images naturelles

**Résultat** :
\[
x^* = f_{\theta^*}(z)
\]

***

### Question 5 : Quelle architecture est recommandée pour Deep Image Prior et pourquoi ?

**Réponse**  :[1]

**Meilleure architecture : U-Net (ou Encoder-Decoder avec skip connections)**

**Raisons** :

**1. Encoder** : Extraction de features multi-échelles
```
Couches profondes → Contexte global
Couches basses → Détails locaux
```

**2. Decoder** : Reconstruction progressive
```
Agrandit progressivement la résolution
```

**3. Skip Connections** : **Crucial** pour inpainting[1]
```
Préserve les détails spatiaux perdus dans le bottleneck
Combine features bas niveau + haut niveau
```

**Comparaison (inpainting complexe)**  :[1]

| Architecture | Performance |
|--------------|-------------|
| Encoder-decoder depth=2 | Manque de détails |
| Encoder-decoder depth=4 | Bon |
| Encoder-decoder depth=6 | Très bon |
| ResNet depth=8 | Artefacts |
| **U-Net depth=5** | **Excellent** ✅ |

**Recommandation TP**  : Encoder-decoder avec **2 skip connections**[1]

***

## 🔬 PARTIE 8 : SITUATIONS CONCRÈTES

### Situation 1 : Restaurer une vieille photo abîmée

**Contexte** : Photo ancienne avec rayures et zones manquantes

**Solution avec Deep Image Prior**  :[1]

```python
# 1. Préparer les données
photo = load_image("old_photo.jpg")  # 512×512×3
mask = create_mask(photo)  # 1 = visible, 0 = rayure/manquant

# 2. Architecture U-Net
class UNet(nn.Module):
    def __init__(self):
        # Encoder avec skip connections
        # Decoder symétrique
        
# 3. Optimisation
z = torch.randn(1, 32, 512, 512).cuda()  # Bruit fixe
model = UNet().cuda()
optimizer = Adam(model.parameters(), lr=0.01)

for iteration in range(5000):
    output = model(z)
    
    # Loss SEULEMENT sur zones visibles
    loss = MSE(output * mask, photo * mask)
    
    # Early stopping si bonne reconstruction
    if iteration % 500 == 0:
        save_checkpoint(output)
    
    loss.backward()
    optimizer.step()

# 4. Résultat
restored_photo = model(z)
```

**Résultat attendu** : Rayures disparues, zones manquantes complétées naturellement

***

### Situation 2 : Améliorer une image basse résolution de caméra de surveillance

**Contexte** : Vidéo de surveillance 128×128, besoin de 512×512 pour identifier un suspect

**Solution avec Deep Image Prior**  :[1]

```python
# 1. Image basse résolution
low_res = load_image("surveillance.jpg")  # 128×128×3

# 2. Modèle de dégradation
def downsampling_model(x):
    return F.interpolate(x, size=(128, 128), mode='bicubic')

# 3. Optimisation
z = torch.randn(1, 32, 512, 512).cuda()  # Haute résolution !
model = EncoderDecoder().cuda()

for iteration in range(3000):
    high_res = model(z)  # 512×512
    predicted_low_res = downsampling_model(high_res)  # 128×128
    
    loss = MSE(predicted_low_res, low_res)
    loss.backward()
    optimizer.step()

# 4. Résultat
super_resolved = model(z)  # 512×512 !
```

**Avantage Deep Image Prior vs classique** :
- Pas besoin de dataset d'entraînement
- Optimisé spécifiquement pour CETTE image

***

### Situation 3 : Nettoyer une image médicale (IRM) bruitée

**Contexte** : IRM avec bruit dû à l'équipement, besoin d'image propre pour diagnostic

**Solution**  :[1]

```python
# 1. IRM bruitée
mri_noisy = load_medical_image("brain_mri.nii")  # 256×256×1 (grayscale)

# 2. Encoder-Decoder (plus simple que U-Net pour débruitage)
model = EncoderDecoder(
    input_channels=32,
    output_channels=1,  # Grayscale
    depth=5
).cuda()

z = torch.randn(1, 32, 256, 256).cuda()
optimizer = Adam(model.parameters(), lr=0.01)

# 3. Optimisation avec early stopping
best_loss = float('inf')
patience = 0

for iteration in range(2000):
    output = model(z)
    loss = MSE(output, mri_noisy)
    
    # Early stopping monitoring
    if iteration > 500:  # Après convergence initiale
        if loss < best_loss:
            best_loss = loss
            best_output = output.clone()
            patience = 0
        else:
            patience += 1
            
        # Arrêter si commence à overfitter
        if patience > 100:
            print(f"Early stopping at iteration {iteration}")
            break
    
    loss.backward()
    optimizer.step()

# 4. Résultat
mri_clean = best_output
```

**Résultat** : IRM nettoyée comparable aux méthodes classiques (NLM, BM3D)[1]

***

## 📖 FORMULES CLÉS

### Problème Inverse[1]
\[
F(u) = v
\]

### Formulation Classique[1]
\[
x^* = \arg\min_x E(x, x_0) + R(x)
\]

### Deep Image Prior[1]
\[
\theta^* = \arg\min_\theta E(f_\theta(z), x_0)
\]
\[
x^* = f_{\theta^*}(z)
\]

### Exemples d'Énergie
- **MSE** : \( E(x, x_0) = \|x - x_0\|^2 \)
- **L1** : \( E(x, x_0) = \|x - x_0\|_1 \)

### Exemples de Régularisation
- **L2** : \( R(x) = \|x\|^2 \)
- **Total Variation** : \( R(x) = TV(x) = \sum_{i,j} \sqrt{(x_{i+1,j} - x_{i,j})^2 + (x_{i,j+1} - x_{i,j})^2} \)

***

## 🎓 POINTS CLÉS À RETENIR

**1. Révolution du Deep Image Prior**  :[1]
> La structure CNN encode déjà beaucoup de connaissance, SANS entraînement sur dataset !

**2. Une seule image suffit**  :[1]
> Pas besoin de millions d'exemples, optimiser sur l'image courante

**3. Early stopping crucial**  :[1]
> Structures apprises en premier, bruit en dernier → Arrêter tôt !

**4. U-Net = meilleure architecture**  :[1]
> Skip connections préservent détails pour inpainting/reconstruction

**5. Applications multiples**  :[1]
> Débruitage, super-résolution, inpainting, suppression artefacts JPEG

***


[20](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/116778225/27308fb7-a6a8-4a9b-8096-6fbfe45e8ed2/DLIM-CM3_TowardGeneration_EN.pdf)
[21](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/116778225/f2560918-a849-4db9-af65-fd8e16f9d3ec/DLIM-CM3_TowardGeneration_EN.pdf)
[22](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/116778225/edd8cbe4-bd17-4fac-94f1-84f75d995aa9/DLIM-CM4_Vision-1.pdf)
