import { useCallback, useEffect, useState } from "react";
import "./App.css";

const API = "/api/v1";

async function request(path, options = {}, token = null) {
  const headers = {
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...options.headers,
  };

  const response = await fetch(path, { ...options, headers });
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

function App() {
  const [token, setToken] = useState(
    () => localStorage.getItem("gusteau_token") || ""
  );
  const [user, setUser] = useState(null);
  const [mode, setMode] = useState("login");
  const [form, setForm] = useState({
    username: "",
    email: "",
    password: "",
    age_group: "",
    gender: "",
  });

  const [menu, setMenu] = useState([]);
  const [categories, setCategories] = useState([]);
  const [recommendations, setRecommendations] = useState([]);
  const [selectedAlgorithm, setSelectedAlgorithm] = useState("h2");
  const [preferences, setPreferences] = useState({
    budget_min_egp: "",
    budget_max_egp: "",
    preferred_categories: [],
    dietary_preferences: [],
    preferred_language: "en",
  });
  const [ratings, setRatings] = useState({});
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("");
  const [page, setPage] = useState("menu");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const notifyError = (e) => {
    setError(e.message || "Something went wrong.");
    setMessage("");
  };

  const loadMenu = useCallback(async () => {
    try {
      const query = new URLSearchParams();
      if (search.trim()) query.set("search", search.trim());
      if (category) query.set("category", category);

      const data = await request(
        `${API}/menu/?${query.toString()}`
      );
      setMenu(data.items || []);
    } catch (e) {
      notifyError(e);
    }
  }, [search, category]);

  const loadCategories = useCallback(async () => {
    try {
      const data = await request(`${API}/menu/categories`);
      setCategories(data.categories || []);
    } catch (e) {
      notifyError(e);
    }
  }, []);

  const loadRecommendations = useCallback(async (
    authToken,
    algorithm = selectedAlgorithm
  ) => {
    const query = new URLSearchParams({
      limit: "12",
      model: algorithm,
    });
    const data = await request(
      `${API}/recommendations/me?${query.toString()}`,
      {},
      authToken
    );
    setRecommendations(data.recommendations || []);
  }, [selectedAlgorithm]);

  const loadAccount = useCallback(async (authToken) => {
    const [profile, savedPreferences, savedRatings] = await Promise.all([
      request(`${API}/auth/me`, {}, authToken),
      request(`${API}/preferences/me`, {}, authToken),
      request(`${API}/ratings/me`, {}, authToken),
    ]);

    setUser(profile);
    setPreferences({
      budget_min_egp: savedPreferences.budget_min_egp ?? "",
      budget_max_egp: savedPreferences.budget_max_egp ?? "",
      preferred_categories: savedPreferences.preferred_categories || [],
      dietary_preferences: savedPreferences.dietary_preferences || [],
      preferred_language: savedPreferences.preferred_language || "en",
    });

    const ratingMap = {};
    for (const item of savedRatings) {
      ratingMap[item.item_id] = item.rating;
    }
    setRatings(ratingMap);

    await loadRecommendations(authToken);
  }, [loadRecommendations]);

  useEffect(() => {
    loadCategories();
  }, [loadCategories]);

  useEffect(() => {
    const timer = setTimeout(loadMenu, 250);
    return () => clearTimeout(timer);
  }, [loadMenu]);

  useEffect(() => {
    if (!token) return;
    loadAccount(token).catch((e) => {
      localStorage.removeItem("gusteau_token");
      setToken("");
      setUser(null);
      notifyError(e);
    });
  }, [token, loadAccount]);

  async function handleAuth(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setMessage("");

    try {
      if (mode === "register") {
        await request(`${API}/auth/register`, {
          method: "POST",
          body: JSON.stringify({
            username: form.username,
            email: form.email,
            password: form.password,
            age_group: form.age_group || null,
            gender: form.gender || null,
          }),
        });
      }

      const result = await request(`${API}/auth/login`, {
        method: "POST",
        body: JSON.stringify({
          email: form.email,
          password: form.password,
        }),
      });

      localStorage.setItem("gusteau_token", result.access_token);
      setToken(result.access_token);
      setMessage("Welcome to GusteauBot!");
    } catch (e) {
      notifyError(e);
    } finally {
      setBusy(false);
    }
  }

  function logout() {
    localStorage.removeItem("gusteau_token");
    setToken("");
    setUser(null);
    setRecommendations([]);
    setRatings({});
    setPage("menu");
    setMessage("You have been signed out.");
  }

  async function saveRating(itemId, value) {
    if (!token) {
      setError("Please sign in before rating dishes.");
      return;
    }

    try {
      await request(`${API}/ratings/`, {
        method: "POST",
        body: JSON.stringify({
          item_id: itemId,
          rating: Number(value),
        }),
      }, token);

      setRatings((old) => ({ ...old, [itemId]: Number(value) }));
      setMessage("Your rating has been saved.");
      await loadRecommendations(token, selectedAlgorithm);
    } catch (e) {
      notifyError(e);
    }
  }

  async function savePreferences(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setMessage("");

    try {
      const payload = {
        budget_min_egp:
          preferences.budget_min_egp === ""
            ? null : Number(preferences.budget_min_egp),
        budget_max_egp:
          preferences.budget_max_egp === ""
            ? null : Number(preferences.budget_max_egp),
        preferred_categories: preferences.preferred_categories,
        dietary_preferences: preferences.dietary_preferences,
        preferred_language: preferences.preferred_language,
      };

      await request(`${API}/preferences/me`, {
        method: "PUT",
        body: JSON.stringify(payload),
      }, token);

      await loadRecommendations(token, selectedAlgorithm);
      setMessage("Preferences saved. Your recommendations are updated.");
      setPage("recommendations");
    } catch (e) {
      notifyError(e);
    } finally {
      setBusy(false);
    }
  }

  function togglePreference(field, value) {
    setPreferences((old) => {
      const values = old[field] || [];
      return {
        ...old,
        [field]: values.includes(value)
          ? values.filter((item) => item !== value)
          : [...values, value],
      };
    });
  }

  const isArabic = preferences.preferred_language === "ar";

  function dishCard(item, recommended = false) {
    const name = isArabic
      ? (item.name_ar || item.name || item.name_en)
      : (item.name_en || item.name);

    return (
      <article className="dish-card" key={item.item_id}>
        <div className="dish-art">
          <span className="dish-art-icon">✦</span>
          <span className="dish-art-id">{item.item_id}</span>
        </div>
        <div className="dish-body">
          <div className="dish-topline">
            <span className="category-tag">{item.category}</span>
            {recommended && (
              <span className="match-tag">
                {(Number(item.hybrid_score || 0) * 100).toFixed(0)}% match
              </span>
            )}
          </div>
          <h3>{name || "Menu item"}</h3>
          <p className="description">
            {item.description || "A delicious choice from our menu."}
          </p>
          <div className="dish-bottom">
            <strong className="price">
              {item.price_egp ?? "—"} <small>EGP</small>
            </strong>
            {!recommended && (
              <label className="rating-control">
                <span>Your rating</span>
                <select
                  value={ratings[item.item_id] || ""}
                  onChange={(e) => saveRating(item.item_id, e.target.value)}
                  disabled={!token}
                  aria-label={`Rate ${name}`}
                >
                  <option value="">Rate</option>
                  {[1, 2, 3, 4, 5].map((n) => (
                    <option key={n} value={n}>{n} ★</option>
                  ))}
                </select>
              </label>
            )}
          </div>

          {recommended && item.component_scores && (
            <div className="score-breakdown">
              {selectedAlgorithm === "h2" ? (
                <>
                  <div><span>Item-Based CF</span><b>{Number(item.component_scores.item_cf ?? 0).toFixed(2)}</b></div>
                  <div><span>Matrix Factorization</span><b>{Number(item.component_scores.matrix_factorization ?? 0).toFixed(2)}</b></div>
                  <div><span>Knowledge-Based</span><b>{Number(item.component_scores.knowledge_based ?? 0).toFixed(2)}</b></div>
                </>
              ) : selectedAlgorithm === "content" ? (
                <>
                  <div><span>TF-IDF Content Similarity</span><b>{Number(item.component_scores.content_similarity ?? 0).toFixed(2)}</b></div>
                  <div><span>Knowledge-Based</span><b>{Number(item.component_scores.knowledge_based ?? 0).toFixed(2)}</b></div>
                  <div className="algorithm-note">
                    {item.recommendation_mode === "cold_start_knowledge"
                      ? "Cold start: based on your saved preferences"
                      : "Ranked by similarity to your rated dishes"}
                  </div>
                </>
              ) : (
                <>
                  <div><span>Demographic Score</span><b>{Number(item.component_scores.demographic_score ?? 0).toFixed(2)}</b></div>
                  <div><span>Predicted Rating</span><b>{Number(item.component_scores.predicted_rating ?? 0).toFixed(2)} / 5</b></div>
                  <div className="algorithm-note">
                    Evidence: {item.demographic_source || "item_average"}
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      </article>
    );
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" onClick={() => setPage("menu")}>
          <span className="brand-mark">G</span>
          <span>Gusteau<span className="brand-light">Bot</span></span>
        </a>
        <nav className="main-nav">
          <button className={page === "menu" ? "active" : ""} onClick={() => setPage("menu")}>Explore Menu</button>
          {token && <>
            <button className={page === "recommendations" ? "active" : ""} onClick={() => setPage("recommendations")}>For You</button>
            <button className={page === "preferences" ? "active" : ""} onClick={() => setPage("preferences")}>Preferences</button>
          </>}
        </nav>
        <div className="account-area">
          {user ? (
            <>
              <span className="user-greeting">Hi, {user.username}</span>
              <button className="outline-button" onClick={logout}>Sign out</button>
            </>
          ) : (
            <button className="primary-button small" onClick={() => setPage("account")}>Sign in</button>
          )}
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-content">
            <span className="eyebrow">PERSONALIZED FOOD DISCOVERY</span>
            <h1>Good food.<br /><em>Great recommendations.</em></h1>
            <p>Discover dishes picked for your taste, preferences, and budget.</p>
            <button className="hero-button" onClick={() => {
              setPage(token ? "recommendations" : "menu");
              document.getElementById("content")?.scrollIntoView({ behavior: "smooth" });
            }}>
              Discover your next favorite <span>↗</span>
            </button>
          </div>
          <div className="hero-decoration" aria-hidden="true">
            <div className="hero-orbit orbit-one"></div>
            <div className="hero-orbit orbit-two"></div>
            <div className="hero-plate"><span>✦</span></div>
            <div className="hero-caption">CURATED FOR YOUR TASTE</div>
          </div>
        </section>

        <section className="content-section" id="content">
          {message && <div className="notice success-notice">{message}<button onClick={() => setMessage("")}>×</button></div>}
          {error && <div className="notice error-notice">{error}<button onClick={() => setError("")}>×</button></div>}

          {page === "account" && (
            <div className="account-panel">
              <div>
                <span className="eyebrow">YOUR FOOD JOURNEY STARTS HERE</span>
                <h2>{mode === "login" ? "Welcome back." : "Create your account."}</h2>
                <p>Sign in to get recommendations tailored to you.</p>
                <div className="account-benefit">✦ &nbsp;Personalized hybrid recommendations</div>
                <div className="account-benefit">✦ &nbsp;Save ratings and food preferences</div>
              </div>
              <form className="account-form" onSubmit={handleAuth}>
                <h3>{mode === "login" ? "Sign in" : "Create account"}</h3>
                {mode === "register" && <>
                  <label>Username<input required minLength="3" value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} /></label>
                  <label>Age group (optional)<input value={form.age_group} onChange={(e) => setForm({ ...form, age_group: e.target.value })} placeholder="e.g. 18-24" /></label>
                  <label>Gender (optional)<select value={form.gender} onChange={(e) => setForm({ ...form, gender: e.target.value })}><option value="">Prefer not to say</option><option value="female">Female</option><option value="male">Male</option><option value="other">Other</option></select></label>
                </>}
                <label>Email address<input required type="email" value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} /></label>
                <label>Password<input required minLength={mode === "register" ? 8 : 1} type="password" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} /></label>
                <button className="primary-button full" disabled={busy}>{busy ? "Please wait..." : mode === "login" ? "Sign in" : "Register"}</button>
                <p className="switch-mode">
                  {mode === "login" ? "New to GusteauBot?" : "Already have an account?"}
                  <button type="button" onClick={() => setMode(mode === "login" ? "register" : "login")}>
                    {mode === "login" ? "Create account" : "Sign in"}
                  </button>
                </p>
              </form>
            </div>
          )}

          {page === "menu" && (
            <>
              <div className="section-heading">
                <div>
                  <span className="eyebrow">MADE TO BE DISCOVERED</span>
                  <h2>Explore the menu</h2>
                  <p>Find something wonderful to enjoy today.</p>
                </div>
                <span className="item-count">{menu.length} dishes</span>
              </div>
              <div className="filters">
                <input className="search-input" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search dishes..." />
                <select value={category} onChange={(e) => setCategory(e.target.value)}>
                  <option value="">All categories</option>
                  {categories.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              {menu.length ? (
                <div className="dish-grid">{menu.map((item) => dishCard(item))}</div>
              ) : <div className="empty-state">No dishes found. Try another search or category.</div>}
            </>
          )}

          {page === "recommendations" && (
            <>
              <div className="section-heading">
                <div>
                  <span className="eyebrow">POWERED BY YOUR TASTE</span>
                  <h2>Picked just for you</h2>
                  <p>Compare live recommendation algorithms using your ratings and preferences.</p>
                </div>
                <button className="outline-button" onClick={() => loadRecommendations(token, selectedAlgorithm).catch(notifyError)}>Refresh picks ↻</button>
              </div>

              <div className="algorithm-selector">
                <label htmlFor="recommendation-model">Recommendation algorithm</label>
                <select
                  id="recommendation-model"
                  value={selectedAlgorithm}
                  onChange={(event) => {
                    const nextModel = event.target.value;
                    setSelectedAlgorithm(nextModel);
                    loadRecommendations(token, nextModel).catch(notifyError);
                  }}
                >
                  <option value="h2">Hybrid H2 (default)</option>
                  <option value="content">Content-Based (TF-IDF)</option>
                  <option value="demographic">Demographic (Age + Gender)</option>
                </select>
              </div>

              {selectedAlgorithm === "h2" ? (
                <div className="model-banner">
                  <div><b>Hybrid H2 — Active</b><span>Item-Based CF 20% · Matrix Factorization 20% · Knowledge-Based 60%</span></div>
                  <span className="model-status">LIVE MODEL</span>
                </div>
              ) : selectedAlgorithm === "content" ? (
                <div className="model-banner content-model-banner">
                  <div><b>Content-Based — TF-IDF</b><span>English name 1.0 · Arabic name 1.0 · Category 1.5 · Description 0.7</span></div>
                  <span className="model-status">LIVE MODEL</span>
                </div>
              ) : (
                <div className="model-banner demographic-model-banner">
                  <div><b>Demographic Recommendation</b><span>Age Group + Gender · Smoothed group ratings · Item-average fallback</span></div>
                  <span className="model-status">LIVE MODEL</span>
                </div>
              )}

              {recommendations.length ? (
                <div className="dish-grid">{recommendations.map((item) => dishCard(item, true))}</div>
              ) : (
                <div className="empty-state">
                  No recommendations are available yet. Update your preferences or rate some dishes.
                </div>
              )}
            </>
          )}

          {page === "preferences" && (
            <>
              <div className="section-heading">
                <div>
                  <span className="eyebrow">MAKE IT YOURS</span>
                  <h2>Your preferences</h2>
                  <p>Help GusteauBot understand what you enjoy.</p>
                </div>
              </div>
              <form className="preferences-panel" onSubmit={savePreferences}>
                <h3>Your budget (EGP)</h3>
                <div className="budget-row">
                  <label>Minimum<input type="number" min="0" value={preferences.budget_min_egp} onChange={(e) => setPreferences({ ...preferences, budget_min_egp: e.target.value })} placeholder="No minimum" /></label>
                  <label>Maximum<input type="number" min="0" value={preferences.budget_max_egp} onChange={(e) => setPreferences({ ...preferences, budget_max_egp: e.target.value })} placeholder="No maximum" /></label>
                </div>
                <h3>Favorite categories</h3>
                <div className="choice-grid">
                  {categories.map((c) => (
                    <label className="choice" key={c}>
                      <input type="checkbox" checked={preferences.preferred_categories.includes(c)} onChange={() => togglePreference("preferred_categories", c)} />
                      <span>{c}</span>
                    </label>
                  ))}
                </div>
                <h3>Dietary preferences</h3>
                <div className="choice-grid">
                  {["vegetarian", "vegan", "halal", "gluten-free", "dairy-free", "low-carb"].map((d) => (
                    <label className="choice" key={d}>
                      <input type="checkbox" checked={preferences.dietary_preferences.includes(d)} onChange={() => togglePreference("dietary_preferences", d)} />
                      <span>{d}</span>
                    </label>
                  ))}
                </div>
                <h3>Display language</h3>
                <select className="language-select" value={preferences.preferred_language} onChange={(e) => setPreferences({ ...preferences, preferred_language: e.target.value })}>
                  <option value="en">English</option>
                  <option value="ar">العربية</option>
                </select>
                <button className="primary-button" disabled={busy}>{busy ? "Saving..." : "Save preferences & update recommendations"}</button>
              </form>
            </>
          )}
        </section>
      </main>

      <footer>
        <div className="footer-brand">GusteauBot<span> Recommendation Cloud</span></div>
        <p>Discover better food through intelligent recommendations.</p>
        <small>Hybrid H2 · Item-Based Collaborative Filtering · Matrix Factorization · Knowledge-Based</small>
      </footer>
    </div>
  );
}

export default App;
