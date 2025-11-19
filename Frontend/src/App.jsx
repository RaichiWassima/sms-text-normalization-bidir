import { useCallback, useRef, useState } from "react";
import "./App.css";

const Icon = ({ name, size = 18 }) => {
  const p = { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round", strokeLinejoin: "round" };
  switch (name) {
    case "bolt": return <svg {...p}><path d="M13 10V3L4 14h7v7l9-11h-7z"/></svg>;
    case "broom": return <svg {...p}><path d="M15 16l-6 6M2 22l8-8 4 4-8 8H2v-4zM14 8l7-7M14 8l2 2M21 1l2 2"/></svg>;
    case "copy": return <svg {...p}><rect x="9" y="9" width="13" height="13" rx="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>;
    case "doc": return <svg {...p}><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/></svg>;
    case "shield-alert": return <svg {...p}><path d="M12 22s8-4 8-10V6l-8-4-8 4v6c0 6 8 10 8 10z"/><path d="M12 8v4"/><path d="M12 16h.01"/></svg>;
    case "chat": return <svg {...p}><path d="M21 15a4 4 0 0 1-4 4H8l-5 3V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4z"/></svg>;
    case "arrows": return <svg {...p}><path d="M7 7h10M7 12h10M7 17h10"/><path d="M4 7l3-3-3 3 3 3M20 17l-3 3 3-3-3-3"/></svg>;
    case "brand": return (
      <svg width="56" height="56" viewBox="0 0 56 56" fill="none">
        <defs><linearGradient id="g" x1="0" y1="0" x2="56" y2="56" gradientUnits="userSpaceOnUse">
          <stop stopColor="#10B981"/><stop offset="0.5" stopColor="#22D3EE"/><stop offset="1" stopColor="#F59E0B"/>
        </linearGradient></defs>
        <rect width="56" height="56" rx="16" fill="url(#g)" />
        <text x="50%" y="54%" textAnchor="middle" fontFamily="Inter" fontWeight="800" fontSize="18" fill="#052014">NS</text>
      </svg>
    );
    case "check": return <svg {...p}><path d="M5 13l4 4L19 7"/></svg>;
    default: return null;
  }
};

const EXAMPLES = {
  sms2text: ["slt cv ?", "tqt t peux venir 2m1", "bjr cmnt t vas", "ss devant la maison"],
  text2sms: ["bonjour comment tu vas", "tu peux venir maintenant", "on se voit demain", "merci beaucoup pour ton aide"],
};

export default function App() {
  const [mode, setMode] = useState("sms2text");
  const [input, setInput] = useState("");
  const [result, setResult] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const inputRef = useRef(null);

  const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:5000";

  const handleConvert = useCallback(async () => {
    setError(""); setResult("");
    if (!input.trim()) { setError("Champ vide."); return; }
    try {
      setLoading(true);
      const url = mode === "sms2text" ? `${API_BASE}/api/sms-to-text` : `${API_BASE}/api/text-to-sms`;
      const body = mode === "sms2text" ? { sms: input.trim() } : { text: input.trim() };
      const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (!res.ok) throw new Error("server");
      const data = await res.json();
      setResult(mode === "sms2text" ? (data.normalized || "") : (data.sms || ""));
    } catch { setError("Impossible de contacter le serveur."); }
    finally { setLoading(false); }
  }, [API_BASE, input, mode]);

  const clearAll = () => { setInput(""); setResult(""); setError(""); inputRef.current?.focus(); };

  const copyResult = async () => {
    if (!result) return;
    await navigator.clipboard.writeText(result);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const fillExample = (txt) => { setInput(txt); setResult(""); setError(""); inputRef.current?.focus(); };

  return (
    
    <div className="page">
      <header className="header">
        <div className="brand">
          <div className="logo"><Icon name="brand" /></div>
          <div className="brand-text">
            <h1>NexSMS Studio</h1>
            <p>Traduisez, simplifiez et transformez vos messages automatiquement avec l’intelligence linguistique.</p>
          </div>
          <div className="credit">Projet réalisé par <strong>Wassima RAICHI</strong></div>
        </div>

        <div className="segmented">
          <button className={`seg-btn ${mode === "sms2text" ? "active" : ""}`} onClick={() => setMode("sms2text")}>
            <Icon name="chat" /> SMS → Texte
          </button>
          <button className={`seg-btn ${mode === "text2sms" ? "active" : ""}`} onClick={() => setMode("text2sms")}>
            <Icon name="arrows" /> Texte → SMS
          </button>
        </div>
      </header>

      <section className="examples">
        {(mode === "sms2text" ? EXAMPLES.sms2text : EXAMPLES.text2sms).map((ex) => (
          <button key={ex} className="ex-card" onClick={() => fillExample(ex)}>{ex}</button>
        ))}
      </section>

      <section className="section">
        <label className="label">{mode === "sms2text" ? "Message SMS" : "Texte normal"}</label>
        <textarea
          ref={inputRef} value={input} onChange={(e) => setInput(e.target.value)}
          className="textarea" rows={6}
          placeholder={mode === "sms2text" ? "Ex : slt cv, tqt t peux venir 2m1" : "Ex : bonjour je veux dire quelque chose"}
        />
        <div className="actions">
          <button className={`btn primary ${loading ? "loading" : ""}`} onClick={handleConvert} disabled={loading}>
            <Icon name="bolt" /> {loading ? "Conversion..." : "Convertir"}
          </button>
          <button className="btn ghost" onClick={clearAll}><Icon name="broom" /> Effacer</button>
        </div>
        {error && <div className="alert"><Icon name="shield-alert" /> {error}</div>}
      </section>

      <section className="section">
        <div className="result-title"><Icon name="doc" /> {mode === "sms2text" ? "Texte normalisé" : "SMS abrégé"}</div>
        <div className={`result ${result ? "hasValue" : ""}`}>
          <pre className="result-text">{result || "Le résultat apparaîtra ici..."}</pre>
          <button className="btn mini" onClick={copyResult} disabled={!result}><Icon name="copy" /> Copier</button>
        </div>
      </section>

      {copied && (
        <div className="toast">
          <Icon name="check" size={20} />
          <span>Texte copié dans le presse-papiers</span>
        </div>
      )}

      <footer className="footer">
        API : {API_BASE} ({mode === "sms2text" ? "/api/sms-to-text" : "/api/text-to-sms"})
      </footer>
    </div>
  );
}
