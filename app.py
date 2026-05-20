"""
Detecteur de Fractures Osseuses — Application Streamlit
Berenice & Lorianna — Track B — Module 2 Deep Learning Vision
Architecture : ResNet-50 fine-tune (backbone degele)
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageClassification
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Identifiant du modele sur HuggingFace Hub (remplacer si necessaire)
HF_REPO_ID = "BASSOGBA/resnet50-fractures-ML"  
CLASS_NAMES  = ['fractured', 'not fractured']
FRACTURE_IDX = 0
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Preprocessing identique a l'entrainement (sans augmentation)
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

@st.cache_resource(show_spinner="Chargement du modele depuis HuggingFace Hub...")
def load_model():
    # Le modele est telecharge une seule fois puis mis en cache en memoire
    model = AutoModelForImageClassification.from_pretrained(
        HF_REPO_ID,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    for param in model.parameters():
        param.requires_grad = True   # Requis pour GradCAM
    model.eval()
    return model

class ResNetWrapper(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.model = m
    def forward(self, x): return self.model(pixel_values=x).logits

def generate_gradcam(model, img_tensor):
    wrapper      = ResNetWrapper(model)
    target_layer = [model.resnet.encoder.stages[-1]]
    with GradCAM(model=wrapper, target_layers=target_layer) as cam:
        heatmap = cam(input_tensor=img_tensor.unsqueeze(0),
                      targets=[ClassifierOutputTarget(FRACTURE_IDX)])[0]
    return heatmap

st.set_page_config(
    page_title = "Detecteur de Fractures Osseuses",
    page_icon  = "\U0001f9b4",
    layout     = "wide",
)

st.sidebar.title("\U0001f52c Parametres & Contexte")
st.sidebar.markdown("Application academique — Module 2 Deep Learning Vision.<br>Modele : **ResNet-50** fine-tune (backbone degele).", unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.info(
    "\u2695\ufe0f **AVERTISSEMENT MEDICAL**\n\n"
    "Prototype de recherche academique uniquement. "
    "Ne remplace en aucun cas l'analyse d'un medecin radiologue. "
    "Tout diagnostic doit etre valide par un praticien qualifie."
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Architecture :** ResNet-50 fine-tune")
st.sidebar.markdown("**Dataset :** ~3 000 radios osseuses")
st.sidebar.markdown("**Classes :** `fractured` | `not fractured`")

st.title("\U0001f9b4 Radiologie d'Urgence — Detection de Fractures")
st.markdown("Systeme d'aide au diagnostic par IA. Uploadez une radiographie pour obtenir une prediction et sa visualisation GradCAM.")

uploaded_file = st.file_uploader("Selectionner une radiographie (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("\U0001f4f7 Radiographie originale")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("\U0001f52c Analyse automatique")
        with st.spinner("Analyse en cours..."):
            model = load_model()
            img_tensor = TRANSFORM(image)

            with torch.no_grad():
                outputs = model(pixel_values=img_tensor.unsqueeze(0))
                probs   = torch.softmax(outputs.logits, dim=-1)[0].numpy()

            pred_idx   = int(probs.argmax())
            pred_class = CLASS_NAMES[pred_idx]
            confidence = float(probs[pred_idx])
            frac_prob  = float(probs[FRACTURE_IDX])

            img_np  = np.array(image.resize((224, 224))).astype(np.float32) / 255.0
            heatmap = generate_gradcam(model, img_tensor)
            overlay = show_cam_on_image(img_np, heatmap, use_rgb=True)

        if pred_class == 'fractured':
            st.error(f"\U0001f6a8 **FRACTURE DETECTEE** — Confiance : {confidence:.1%}")
        else:
            st.success(f"\u2705 **Pas de fracture** — Confiance : {confidence:.1%}")

        st.markdown(f"**Probabilite de fracture :** {frac_prob:.1%}")
        st.progress(frac_prob)
        st.markdown("---")
        st.markdown("**\U0001f50d Carte GradCAM — zones decisives (rouge = fort impact) :**")
        st.image(overlay, use_container_width=True, caption="Les zones rouges indiquent la ou le modele a concentre son attention.")

    st.markdown("---")
    st.error(
        "\u2695\ufe0f **AVERTISSEMENT** — Outil d'aide a la decision uniquement. "
        "Ne remplace pas le diagnostic d'un radiologue. "
        "Toute decision medicale doit etre validee par un professionnel de sante."
    )

    with st.expander("\u2753 Comment fonctionne ce systeme ?"):
        st.markdown("""
        **Architecture :** ResNet-50 fine-tune sur ~3 000 radiographies osseuses avec backbone entierement degele.

        **GradCAM :** calcule les gradients de la couche convolutive finale pour montrer quelles zones ont influence la prediction. Une heatmap sur l'os = bon signe de fiabilite.

        **Limites :** entraane sur un seul dataset Kaggle, pas valide sur plusieurs hopitaux, pas de detection d'images hors-domaine.
        """)
else:
    st.info("\U0001f4a1 Uploadez une radiographie osseuse pour demarrer l'analyse.")
