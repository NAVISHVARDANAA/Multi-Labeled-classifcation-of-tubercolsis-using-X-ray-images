import hashlib
import io
import json
from pathlib import Path
import streamlit as st
from PIL import ImageDraw
from imaging import load_image, preprocess, statistics, histogram
from pipeline import model_status, run_pipeline

st.set_page_config(page_title='CXR Research Lab', page_icon='🔬', layout='wide')
st.markdown('''<style>.stApp{background:#f4f7fc}h1,h2,h3{color:#102748}
div[data-testid="stMetric"]{background:white;padding:16px;border:1px solid #dce4ef;border-radius:12px}
</style>''', unsafe_allow_html=True)
st.title('CXR Research Lab')
st.caption('Chest X-ray inspection · Lesion detection · Abnormality classification')
st.warning('Research use only. This application cannot establish a tuberculosis diagnosis. Use de-identified images.')
folder = Path(__file__).parent / 'models'
available = model_status(folder)
with st.sidebar:
    st.header('Analysis settings')
    size = st.selectbox('Prepared image size', [640, 512, 1024])
    equalize = st.checkbox('Histogram equalization', help='Use only when this matches model training.')
    threshold = st.slider('Detection confidence threshold', 0.05, 0.95, 0.50, 0.05)
    st.divider()
    st.subheader('Model availability')
    for name, ready in available.items():
        st.write(f'{name}: {"Installed" if ready else "Awaiting trained weights"}')
    st.caption('Images remain in this server session. They are not saved by the application.')

st.markdown('**01 EDA & preprocessing**　 /　 **02 YOLOv5**　 /　 **03 Faster R-CNN**　 /　 **04 Classification**')
uploaded = st.file_uploader('Upload a de-identified chest X-ray', type=['png','jpg','jpeg'], help='PNG or JPEG, up to 20 MB. DICOM is not supported.')
if uploaded is None:
    st.info('Upload an image to inspect its pixels and prepare it for the model pipeline.')
    with st.expander('About this research flow'):
        st.write('Based on Multi-Label Classification For Diagnosis Of Tuberculosis From Chest X-Ray Images, by Navish Vardanaa S and coauthors. The paper describes EDA, YOLOv5, Faster R-CNN and binary classification. Its reported 86% performance has not been independently reproduced here.')
    st.stop()

data = uploaded.getvalue()
try:
    original = load_image(data)
    prepared = preprocess(original, size, equalize)
except ValueError as exc:
    st.error(str(exc)); st.stop()
signature = (hashlib.sha256(data).hexdigest(), size, equalize, threshold)
if st.session_state.get('signature') != signature:
    st.session_state['signature'] = signature
    st.session_state.pop('prediction', None)
metrics = statistics(original)
a,b,c,d = st.columns(4)
a.metric('Image dimensions', f'{original.width} × {original.height}')
b.metric('Mean intensity', f'{metrics["mean_intensity"]:.1f} / 255')
c.metric('Intensity spread', f'{metrics["std_intensity"]:.1f}')
d.metric('Prepared size', f'{size} × {size}')
inspect, results, report = st.tabs(['Image workspace', 'Model results', 'Export report'])
with inspect:
    left,right = st.columns(2)
    left.image(original, caption='Original · grayscale', use_container_width=True)
    right.image(prepared, caption='Prepared · aspect ratio preserved with padding', use_container_width=True)
    st.subheader('Pixel intensity distribution')
    st.bar_chart(histogram(original), height=200)
    if metrics['std_intensity'] < 10:
        st.warning('Low pixel variation: inspect image quality before analysis.')
    buf = io.BytesIO(); prepared.save(buf, format='PNG')
    st.download_button('Download prepared image', buf.getvalue(), 'prepared-xray.png', 'image/png')
with results:
    if not all(available.values()):
        st.info('Prediction unavailable: trained YOLOv5, Faster R-CNN and classifier weights have not been installed. Preprocessing and EDA are available.')
    if st.button('Run model pipeline', type='primary', disabled=not all(available.values())):
        try:
            config = json.loads((folder / 'config.json').read_text())
            if bool(config['equalize']) != equalize:
                raise ValueError('Equalization setting must match the model configuration.')
            with st.spinner('Running the three model stages…'):
                st.session_state['prediction'] = run_pipeline(prepared, folder, threshold)
        except Exception as exc:
            st.session_state.pop('prediction', None)
            st.error(f'Analysis stopped: {exc}')
    prediction = st.session_state.get('prediction')
    if prediction:
        st.subheader(f'Research classification: {prediction["classification"]}')
        st.metric('Model abnormality probability', f'{prediction["abnormal_probability"]:.1%}')
        st.caption('This is a model output, not validated diagnostic confidence.')
        overlay = prepared.convert('RGB'); draw = ImageDraw.Draw(overlay)
        for lesion in prediction['lesions']:
            draw.rectangle(lesion['box'], outline='#22d3ee', width=3)
            draw.text(tuple(lesion['box'][:2]), f'{lesion["label"]} {lesion["confidence"]:.2f}', fill='#22d3ee')
        st.image(overlay, caption='Refined lesion detections', use_container_width=True)
        if prediction['lesions']: st.dataframe(prediction['lesions'], use_container_width=True)
        else: st.write('No detections above the selected threshold. This does not rule out disease.')
with report:
    record = {'application': 'CXR Research Lab', 'status': 'preprocessing_only',
              'image_statistics': metrics, 'preprocessing': {'size': size, 'equalize': equalize, 'method': 'grayscale; aspect-preserving padding'},
              'models_available': available, 'prediction': st.session_state.get('prediction'),
              'notice': 'Research only; not for clinical diagnosis. Paper performance is not reproduced.'}
    if record['prediction']: record['status'] = 'research_prediction'
    st.json(record)
    st.download_button('Download research report', json.dumps(record, indent=2), 'cxr-research-report.json', 'application/json')
