import os
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input

# =========================
# Flask
# =========================
app = Flask(__name__)
CORS(app)

# =========================
# Utils chemins
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
def P(*parts): return os.path.join(BASE_DIR, *parts)

# =========================
# Fichiers modèles
# =========================
# SMS -> TEXTE
MODEL_SMS2TEXT = P("seq2seq_sms2norm_char.keras")   # change si besoin
SRC_C2I_S2T    = P("src_char2idx.json")
TGT_C2I_S2T    = P("tgt_char2idx.json")

# TEXTE -> SMS
MODEL_TEXT2SMS = P("best_text2sms.keras")                # change si besoin
SRC_C2I_T2S    = P("src_text_char2idx.json")
TGT_C2I_T2S    = P("tgt_sms_char2idx.json")

# =========================
# Charger SMS -> TEXTE (robuste)
# =========================
SMS2TEXT_AVAILABLE = os.path.exists(MODEL_SMS2TEXT) and os.path.exists(SRC_C2I_S2T) and os.path.exists(TGT_C2I_S2T)
if SMS2TEXT_AVAILABLE:
    model = load_model(MODEL_SMS2TEXT, compile=False)
    with open(SRC_C2I_S2T, "r", encoding="utf-8") as f:
        src_char2idx = json.load(f)
    with open(TGT_C2I_S2T, "r", encoding="utf-8") as f:
        tgt_char2idx = json.load(f)

    src_idx2char = {i: c for c, i in src_char2idx.items()}
    tgt_idx2char = {i: c for c, i in tgt_char2idx.items()}

    encoder_inputs = model.inputs[0]
    decoder_inputs = model.inputs[1]
    max_encoder_len = int(encoder_inputs.shape[1])
    max_decoder_len = int(decoder_inputs.shape[1])

    PAD_TGT = tgt_char2idx["<pad>"]
    SOS_TGT = tgt_char2idx["<sos>"]
    EOS_TGT = tgt_char2idx["<eos>"]
    UNK_SRC = src_char2idx["<unk>"]

    # Encoder / Decoder (inférence)
    enc_emb_layer = model.get_layer("encoder_embedding")
    enc_lstm_layer = model.get_layer("encoder_lstm")
    enc_emb = enc_emb_layer(encoder_inputs)
    _, state_h_enc, state_c_enc = enc_lstm_layer(enc_emb)
    encoder_model = Model(encoder_inputs, [state_h_enc, state_c_enc])

    dec_emb_layer = model.get_layer("decoder_embedding")
    dec_lstm_layer = model.get_layer("decoder_lstm")
    dec_dense = model.get_layer("decoder_dense")
    latent_dim = dec_lstm_layer.units

    dec_input_token = Input(shape=(1,), name="dec_input_token")
    dec_state_input_h = Input(shape=(latent_dim,), name="dec_state_h")
    dec_state_input_c = Input(shape=(latent_dim,), name="dec_state_c")
    dec_states_inputs = [dec_state_input_h, dec_state_input_c]

    dec_emb = dec_emb_layer(dec_input_token)
    dec_outputs, dec_h, dec_c = dec_lstm_layer(dec_emb, initial_state=dec_states_inputs)
    dec_states = [dec_h, dec_c]
    dec_outputs = dec_dense(dec_outputs)

    decoder_model = Model(
        [dec_input_token] + dec_states_inputs,
        [dec_outputs] + dec_states
    )
else:
    src_char2idx = tgt_char2idx = {}
    max_encoder_len = max_decoder_len = 0
    PAD_TGT = SOS_TGT = EOS_TGT = UNK_SRC = 0

# =========================
# Dictionnaires (SMS -> TEXTE)
# =========================
# Remarque : mapping par token (split espaces). On garde volontairement des variantes fréquentes, typos,
# et quelques mots Darija courants (vers FR standard).
LEXICON = {
    # Salutations
    "slt":"salut","slm":"salut","salam":"salut","salem":"salut","cc":"coucou","coucouu":"coucou",
    "bjr":"bonjour","bnjr":"bonjour","bj":"bonjour","bsr":"bonsoir","bsoir":"bonsoir","hey":"salut","yo":"salut",
    # Politesse / réactions
    "svp":"s'il vous plaît","stp":"s'il te plaît","plz":"s'il te plaît","pls":"s'il te plaît",
    "dsl":"désolé","deso":"désolé","mdr":"mort de rire","ptdr":"pété de rire","lol":"rire","xd":"rire",
    "thx":"merci","tkx":"merci","mrc":"merci","merciii":"merci","thnks":"merci",
    # Temps / date
    "2m1":"demain","2main":"demain","ajd":"aujourd'hui","auj":"aujourd'hui","hier":"hier",
    "aprem":"après-midi","aprèm":"après-midi","soiré":"soirée",
    # Abréviations clés
    "cv":"ça va","tqt":"t'inquiète","tkt":"t'inquiète","oklm":"au calme","pk":"pourquoi","pq":"pourquoi",
    "pcq":"parce que","pck":"parce que","dk":"d'accord","dac":"d'accord","ok":"d'accord","jspr":"j'espère",
    "jsp":"je ne sais pas","jcrois":"je crois","jv":"je vais","g":"j'ai","gt":"j'étais","t":"tu","vs":"vous","ns":"nous",
    "pr":"pour","pdt":"pendant","qd":"quand","qq":"quelque","qqch":"quelque chose","qdmm":"quand même",
    "dc":"donc","dcp":"donc","mtnt":"maintenant","mnt":"maintenant","avc":"avec","ss":"sans","svt":"souvent",
    "bcp":"beaucoup","tt":"tout","ttt":"tout","ttlmnd":"tout le monde","tt_le_mnd":"tout le monde",
    "ms":"mais","mr":"monsieur","mme":"madame","mm":"même","qqn":"quelqu'un","qq1":"quelqu'un",
    "dja":"déjà","tjrs":"toujours","tjr":"toujours","r1":"rien","koi":"quoi","pa":"pas","pb":"problème",
    "pblm":"problème","prblm":"problème","pbm":"problème","rdv":"rendez-vous","msg":"message","sms":"message",
    "tel":"téléphone","appl":"appel","app":"appel","fb":"facebook","insta":"instagram","snap":"snapchat","twt":"twitter",
    "yt":"youtube",
    # Sentiments / état
    "trkl":"tranquille","tranquil":"tranquille","chui":"je suis","jsuis":"je suis","jsuisenrte":"je suis en route",
    "sltcv":"salut ça va","cvtoi":"ça va et toi","hmd":"hamdoullah","hamd":"hamdoullah",
    # Directions / actions / verbes
    "rte":"route","suisenrte":"je suis en route","arriv":"arrivé","vien":"viens","v1":"viens",
    # Numériques / expressions courtes
    "a+":"à plus","a++":"à plus","a2m1":"à demain","b1":"bien","g1":"j'ai un","t1":"tu as un","c1":"c'est un",
    "9a":"ça",
    # Son/phonétique
    "chépa":"je ne sais pas","ché":"je sais","ya":"il y a","yavait":"il y avait","y’a":"il y a",
    "tain":"putain","pke":"parce que","ct":"c'était","c":"c'est","cé":"c'est","sa":"ça","kel":"quel",
    "kelk":"quelque","kelle":"quelle","ske":"ce que","gsp":"je ne sais pas","jp":"je peux","jpeux":"je peux",
    "pe":"peux",
    # Darija -> FR standard simple
    "safi":"c'est bon","hibat":"cadeau","bzaaf":"beaucoup","bzzaf":"beaucoup","zwin":"joli","wakha":"d'accord",
    "mzyan":"bien","smahli":"pardon","lah":"dieu","inchaallah":"si dieu le veut","inchallah":"si dieu le veut"
}

def _clean_spaces(text: str) -> str:
    # compacte espaces
    return " ".join(text.split())

def rule_based_normalize(sms: str) -> str:
    # remplace par tokens (sans toucher la ponctuation collée à droite)
    tokens = sms.lower().strip().split()
    out = []
    for t in tokens:
        out.append(LEXICON.get(t, t))
    return _clean_spaces(" ".join(out))

def encode_sms(text: str):
    text = text.lower().strip()
    seq = [src_char2idx["<sos>"]]
    for ch in text:
        seq.append(src_char2idx.get(ch, UNK_SRC))
    seq.append(src_char2idx["<eos>"])
    if len(seq) > max_encoder_len:
        seq = seq[:max_encoder_len]
        if seq[-1] != src_char2idx["<eos>"]:
            seq[-1] = src_char2idx["<eos>"]
    else:
        seq += [src_char2idx["<pad>"]] * (max_encoder_len - len(seq))
    return np.array(seq, dtype="int32").reshape(1, -1)

def normalize_sms_model(sms_text: str) -> str:
    states = encoder_model.predict(encode_sms(sms_text), verbose=0)
    target = np.array([[SOS_TGT]], dtype="int32")
    decoded = []
    for _ in range(max_decoder_len):
        logits, h, c = decoder_model.predict([target] + states, verbose=0)
        idx = int(np.argmax(logits[0, -1, :]))
        if idx == EOS_TGT: break
        if idx not in (PAD_TGT, SOS_TGT):
            decoded.append(tgt_idx2char[idx])
        target = np.array([[idx]], dtype="int32")
        states = [h, c]
    return _clean_spaces("".join(decoded).strip())

def normalize_sms_final(sms_text: str) -> str:
    sms_text = sms_text.strip()
    if not sms_text:
        return ""
    # si pas de modèle, règles seules
    if not SMS2TEXT_AVAILABLE:
        return rule_based_normalize(sms_text)
    rb = rule_based_normalize(sms_text)
    # courts/typiques -> faire confiance aux règles
    if len(sms_text.split()) <= 3 and rb != sms_text.lower():
        return rb
    model_out = normalize_sms_model(sms_text)
    if not model_out.strip():
        return rb
    return model_out

# =========================
# Charger TEXTE -> SMS (robuste)
# =========================
TEXT2SMS_AVAILABLE = os.path.exists(MODEL_TEXT2SMS) and os.path.exists(SRC_C2I_T2S) and os.path.exists(TGT_C2I_T2S)
if TEXT2SMS_AVAILABLE:
    t2s_model = load_model(MODEL_TEXT2SMS, compile=False)
    with open(SRC_C2I_T2S, "r", encoding="utf-8") as f:
        t2s_src_c2i = json.load(f)
    with open(TGT_C2I_T2S, "r", encoding="utf-8") as f:
        t2s_tgt_c2i = json.load(f)

    t2s_src_i2c = {i: c for c, i in t2s_src_c2i.items()}
    t2s_tgt_i2c = {i: c for c, i in t2s_tgt_c2i.items()}

    t2s_enc_in = t2s_model.inputs[0]
    t2s_dec_in = t2s_model.inputs[1]
    t2s_max_enc = int(t2s_enc_in.shape[1])
    t2s_max_dec = int(t2s_dec_in.shape[1])

    T2S_PAD = t2s_tgt_c2i["<pad>"]; T2S_SOS = t2s_tgt_c2i["<sos>"]; T2S_EOS = t2s_tgt_c2i["<eos>"]; T2S_UNK = t2s_src_c2i["<unk>"]

    # Reconstruire encoder/decoder
    t2s_enc_emb = t2s_model.get_layer("encoder_embedding_t2s")(t2s_enc_in)
    t2s_enc_lstm = t2s_model.get_layer("encoder_lstm_t2s")
    _, t2s_h, t2s_c = t2s_enc_lstm(t2s_enc_emb)
    t2s_encoder_model = Model(t2s_enc_in, [t2s_h, t2s_c])

    t2s_dec_emb_layer = t2s_model.get_layer("decoder_embedding_t2s")
    t2s_dec_lstm_layer = t2s_model.get_layer("decoder_lstm_t2s")
    t2s_dec_dense = t2s_model.get_layer("decoder_dense_t2s")
    t2s_latent = t2s_dec_lstm_layer.units

    t2s_dec_token = Input(shape=(1,), name="t2s_dec_token")
    t2s_h_in = Input(shape=(t2s_latent,), name="t2s_h_in")
    t2s_c_in = Input(shape=(t2s_latent,), name="t2s_c_in")
    t2s_states_in = [t2s_h_in, t2s_c_in]

    t2s_dec_emb = t2s_dec_emb_layer(t2s_dec_token)
    t2s_out, t2s_h_o, t2s_c_o = t2s_dec_lstm_layer(t2s_dec_emb, initial_state=t2s_states_in)
    t2s_logits = t2s_dec_dense(t2s_out)
    t2s_decoder_model = Model([t2s_dec_token] + t2s_states_in, [t2s_logits, t2s_h_o, t2s_c_o])

def t2s_encode(text: str):
    t = text.lower().strip()
    if not TEXT2SMS_AVAILABLE:
        return None
    seq = [t2s_src_c2i["<sos>"]] + [t2s_src_c2i.get(ch, T2S_UNK) for ch in t] + [t2s_src_c2i["<eos>"]]
    if len(seq) > t2s_max_enc:
        seq = seq[:t2s_max_enc]
        if seq[-1] != t2s_src_c2i["<eos>"]:
            seq[-1] = t2s_src_c2i["<eos>"]
    else:
        seq += [t2s_src_c2i["<pad>"]] * (t2s_max_enc - len(seq))
    return np.array(seq, dtype="int32").reshape(1, -1)

def text2sms_model_api(text: str) -> str:
    states = t2s_encoder_model.predict(t2s_encode(text), verbose=0)
    token = np.array([[T2S_SOS]], dtype="int32")
    out = []
    for _ in range(t2s_max_dec):
        logits, h, c = t2s_decoder_model.predict([token] + states, verbose=0)
        idx = int(np.argmax(logits[0, -1, :]))
        if idx == T2S_EOS: break
        if idx not in (T2S_PAD, T2S_SOS):
            out.append(t2s_tgt_i2c[idx])
        token = np.array([[idx]], dtype="int32")
        states = [h, c]
    return _clean_spaces("".join(out).strip())

# =========================
# Dictionnaire (TEXTE -> SMS)
# =========================
# On mappe expressions multi-mots d'abord; puis mots simples (ordre longueur décroissante).
LEX_N2S = {
    # multi-mots fréquents
    "s'il vous plaît":"svp","s'il te plaît":"stp","quelque chose":"qqch","tout le monde":"tt lmnd",
    "aujourd'hui":"ajd","après-midi":"aprem","rendez-vous":"rdv","il y a":"ya","il y avait":"yavait",
    "ça va et toi":"cvtoi","je ne sais pas":"jsp","ne t'inquiète pas":"tqt","n'inquiète pas":"tqt",
    "t'inquiète pas":"tqt","je suis en route":"suis en rte","tu peux venir maintenant":"t peux venir mtnt",
    "on se voit demain":"on se vt 2m1","merci beaucoup":"thx bcp","parce que":"pcq","d'accord":"dac",

    # mots simples
    "bonjour":"bjr","bonsoir":"bsr","salut":"slt","coucou":"cc","merci":"thx","beaucoup":"bcp",
    "pourquoi":"pk","maintenant":"mtnt","demain":"2m1","avec":"avc","sans":"ss","souvent":"svt",
    "toujours":"tjrs","déjà":"dja","problème":"pb","message":"msg","téléphone":"tel","appel":"appl",
    "facebook":"fb","instagram":"insta","snapchat":"snap","twitter":"twt","youtube":"yt",
    "tranquille":"trkl","je suis":"chui","je vais":"jv","j'étais":"gt","j'ai":"g","tu":"t",
    "pour":"pr","pendant":"pdt","quand":"qd","quelque":"qq","même":"mm","mais":"ms",
    "quelqu'un":"qqn","rien":"r1","quoi":"koi","bien":"b1","viens":"vien","à plus":"a+",
    "c'est":"c","c'était":"ct","ça":"sa",
}

def rules_n2s(text: str) -> str:
    t = text.lower().strip()
    # expressions longues d'abord
    items = sorted(LEX_N2S.items(), key=lambda kv: -len(kv[0]))
    for k, v in items:
        t = t.replace(k, v)
    return _clean_spaces(t)

def text2sms_final_api(text: str) -> str:
    rb = rules_n2s(text)
    if not TEXT2SMS_AVAILABLE:
        return rb
    # courts -> faire confiance aux règles
    if len(text.split()) <= 4 and rb != text.lower():
        return rb
    hyp = text2sms_model_api(text)
    if not hyp.strip():
        return rb
    return hyp

# =========================
# API
# =========================
@app.route("/", methods=["GET"])
def root():
    return (
        "<h3>SMS Normalizer API</h3>"
        "<p>POST /api/sms-to-text  {\"sms\":\"slt cv\"}</p>"
        "<p>POST /api/text-to-sms {\"text\":\"bonjour\"}</p>"
        "<p>GET  /api/health</p>",
        200,
        {"Content-Type": "text/html; charset=utf-8"},
    )

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "sms2text": SMS2TEXT_AVAILABLE,
        "text2sms": TEXT2SMS_AVAILABLE
    })

@app.route("/api/sms-to-text", methods=["POST"])
def sms_to_text():
    data = request.get_json(force=True)
    sms = data.get("sms", "")
    normalized = normalize_sms_final(sms)
    return jsonify({"sms": sms, "normalized": normalized})

@app.route("/api/text-to-sms", methods=["POST"])
def text_to_sms():
    data = request.get_json(force=True)
    txt = data.get("text", "")
    sms = text2sms_final_api(txt)
    return jsonify({"text": txt, "sms": sms})

if __name__ == "__main__":
    app.run(port=5000, debug=True)
