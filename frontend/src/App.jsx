import { useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);

  function handleFileChange(e) {
    const selectedFile = e.target.files[0];
    setFile(selectedFile);
    setResults([]);

    if (selectedFile) {
      setPreview(URL.createObjectURL(selectedFile));
    }
  }

  async function handleSearch() {
    if (!file) return;

    setLoading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_URL}/search?top_k=5`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Search failed with status ${response.status}`);
      }

      const data = await response.json();
      setResults(data.results);
    } catch (err) {
      console.error(err);
      setResults([]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page">
      <section className="hero">
        <div>
          <p className="eyebrow">AI Fashion Search</p>
          <h1>FashionFinder</h1>
          <p className="subtitle">
            Upload a clothing image and find visually similar fashion items using
            your fine-tuned CLIP model.
          </p>
        </div>
      </section>

      <main className="content">
        <div className="upload-card">
          <h2>Upload Image</h2>
          <p className="small-text">Choose a clothing image to search from.</p>

          <label className="file-label">
            <input type="file" accept="image/*" onChange={handleFileChange} />
            Select Image
          </label>

          {preview ? (
            <img className="preview" src={preview} alt="Uploaded preview" />
          ) : (
            <div className="empty-preview">No image selected</div>
          )}

          <button onClick={handleSearch} disabled={!file || loading}>
            {loading ? "Searching..." : "Find Similar Images"}
          </button>
        </div>

        <div className="results-section">
          <div className="results-header">
            <h2>Results</h2>
            <p>
              {results.length > 0
                ? `${results.length} matches found`
                : "Upload an image to begin"}
            </p>
          </div>

          <div className="results-grid">
            {results.map((item, index) => (
              <div className="card" key={index}>
                <img
                  src={item.image_url}
                  alt={`Similar fashion item ${index + 1}`}
                />
                <div className="card-info">
                  <p>Match #{index + 1}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;