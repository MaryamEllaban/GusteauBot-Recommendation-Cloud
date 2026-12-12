#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/c/Users/marya/Documents/GusteauBot Recommendation Cloud"
cd "$ROOT"

echo "=========================================="
echo "GUSTEAUBOT - BUILD REACT FRONTEND"
echo "=========================================="

mkdir -p frontend/src

cat > frontend/src/App.jsx <<'JS'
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
  });

  const [menu, setMenu] = useState([]);
  const [categories, setCategories] = useState([]);
  const [recommendations, setRecommendations] = useState([]);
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

  const loadRecommendations = useCallback(async (authToken) => {
    const data = await request(
      `${API}/recommendations/me?limit=12`,
      {},
      authToken
    );
    setRecommendations(data.recommendations || []);
  }, []);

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
      await loadRecommendations(token);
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

      await loadRecommendations(token);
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
              <div>
                <span>Item-CF</span>
                <b>{Number(item.component_scores.item_cf).toFixed(2)}</b>
              </div>
              <div>
                <span>Matrix Factorization</span>
                <b>{Number(item.component_scores.matrix_factorization).toFixed(2)}</b>
              </div>
              <div>
                <span>Knowledge-Based</span>
                <b>{Number(item.component_scores.knowledge_based).toFixed(2)}</b>
              </div>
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
                  <p>Your personalized H2 hybrid recommendations.</p>
                </div>
                <button className="outline-button" onClick={() => loadRecommendations(token).catch(notifyError)}>Refresh picks ↻</button>
              </div>
              <div className="model-banner">
                <div><b>Hybrid H2</b><span>Item-CF 20% · Matrix Factorization 20% · Knowledge-Based 60%</span></div>
                <span className="model-status">ACTIVE MODEL</span>
              </div>
              {recommendations.length ? (
                <div className="dish-grid">{recommendations.map((item) => dishCard(item, true))}</div>
              ) : (
                <div className="empty-state">
                  No recommendations are available yet. Update your preferences or explore the menu.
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
JS

cat > frontend/src/index.css <<'CSS'
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,500;1,600&display=swap');

:root {
  font-family: 'DM Sans', sans-serif;
  color: #28251f;
  background: #f8f6f1;
  font-synthesis: none;
  text-rendering: optimizeLegibility;
  -webkit-font-smoothing: antialiased;
  font-optical-sizing: auto;
  font-weight: 400;
}
* { box-sizing: border-box; }
body { margin: 0; min-width: 360px; min-height: 100vh; }
button, input, select { font: inherit; }
button { cursor: pointer; }
button:disabled { cursor: wait; opacity: .65; }
a { color: inherit; text-decoration: none; }
CSS

cat > frontend/src/App.css <<'CSS'
#root { min-height: 100vh; }
.app-shell { min-height: 100vh; }
.topbar { height: 78px; padding: 0 7%; display: flex; align-items: center; justify-content: space-between; background: #fff; border-bottom: 1px solid #ece8df; gap: 24px; }
.brand { display: flex; align-items: center; gap: 11px; font-size: 21px; font-weight: 700; letter-spacing: -.8px; white-space: nowrap; }
.brand-mark { width: 36px; height: 36px; display: grid; place-items: center; background: #263c32; color: #e8c98c; border-radius: 50%; font-family: Georgia, serif; font-size: 22px; }
.brand-light { color: #a8793e; font-weight: 500; }
.main-nav { display: flex; gap: 8px; height: 100%; align-items: center; }
.main-nav button { border: 0; background: transparent; color: #77736a; padding: 12px 14px; font-size: 13px; }
.main-nav button.active, .main-nav button:hover { color: #263c32; }
.main-nav button.active { box-shadow: inset 0 -2px #b88c51; }
.account-area { display: flex; align-items: center; gap: 14px; white-space: nowrap; }
.user-greeting { font-size: 13px; color: #69655d; }
.primary-button, .hero-button { border: 0; background: #263c32; color: white; border-radius: 5px; padding: 13px 20px; font-weight: 600; transition: .2s; }
.primary-button:hover, .hero-button:hover { background: #385647; transform: translateY(-1px); }
.primary-button.small { padding: 10px 17px; font-size: 13px; }
.primary-button.full { width: 100%; margin-top: 8px; }
.outline-button { border: 1px solid #d7d0c3; border-radius: 5px; background: transparent; color: #343c32; padding: 10px 15px; font-size: 13px; font-weight: 600; }
.outline-button:hover { border-color: #263c32; background: #f3f1eb; }
.hero { min-height: 420px; background: #263c32; color: #fff; display: flex; align-items: center; padding: 55px 12%; position: relative; overflow: hidden; }
.hero-content { max-width: 570px; position: relative; z-index: 2; }
.eyebrow { color: #a47e4b; font-size: 10px; letter-spacing: 2px; font-weight: 700; display: block; margin-bottom: 14px; }
.hero .eyebrow { color: #d9bb83; }
.hero h1 { font-family: 'Playfair Display', Georgia, serif; font-size: clamp(43px, 5vw, 65px); line-height: 1.08; letter-spacing: -1.5px; margin: 0; font-weight: 500; }
.hero h1 em { color: #e0c28e; font-weight: 500; }
.hero-content p { color: #d2d6ce; font-size: 15px; margin: 22px 0 27px; }
.hero-button { background: #e2c18a; color: #263c32; padding: 14px 19px; }
.hero-button:hover { background: #f0d5a6; }
.hero-button span { margin-left: 17px; }
.hero-decoration { position: absolute; width: 390px; height: 390px; right: 13%; top: 12px; display: grid; place-items: center; opacity: .95; }
.hero-orbit { position: absolute; border: 1px solid rgba(225,196,145,.25); border-radius: 50%; }
.orbit-one { width: 340px; height: 340px; }
.orbit-two { width: 270px; height: 270px; }
.hero-plate { width: 205px; height: 205px; border: 13px solid #e7dfce; border-radius: 50%; background: #f6f0e3; box-shadow: 0 15px 45px #15271e88, inset 0 0 0 5px #c8b99e; display: grid; place-items: center; color: #b68b51; font-size: 74px; }
.hero-caption { position: absolute; bottom: 8px; color: #d9bb83; letter-spacing: 3px; font-size: 9px; }
.content-section { max-width: 1180px; margin: 0 auto; padding: 65px 30px 90px; min-height: 430px; }
.section-heading { display: flex; align-items: end; justify-content: space-between; gap: 20px; margin-bottom: 28px; }
.section-heading h2, .account-panel h2 { font-family: 'Playfair Display', Georgia, serif; font-size: 39px; font-weight: 500; letter-spacing: -.7px; margin: 0 0 8px; color: #29392f; }
.section-heading p, .account-panel > div > p { color: #827e74; margin: 0; font-size: 14px; }
.item-count { color: #8c806c; font-size: 12px; }
.filters { display: flex; gap: 12px; margin-bottom: 25px; }
.filters input, .filters select, .language-select { border: 1px solid #e4dfd4; background: #fff; border-radius: 5px; padding: 12px 14px; color: #45433d; outline: none; }
.filters input:focus, .filters select:focus, input:focus, select:focus { border-color: #a98755; }
.search-input { flex: 1; min-width: 100px; }
.filters select { min-width: 190px; }
.dish-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 20px; }
.dish-card { background: #fff; border: 1px solid #eee9df; border-radius: 7px; overflow: hidden; transition: .2s; }
.dish-card:hover { transform: translateY(-3px); box-shadow: 0 12px 28px #40351b10; }
.dish-art { height: 125px; background: linear-gradient(135deg, #e9e3d6, #d9ddcf); display: flex; justify-content: space-between; align-items: center; padding: 20px; color: #8b7959; }
.dish-art-icon { width: 65px; height: 65px; display: grid; place-items: center; border: 1px solid #b8a987; border-radius: 50%; font-size: 32px; font-family: Georgia, serif; }
.dish-art-id { font-size: 10px; letter-spacing: 1px; color: #777464; }
.dish-body { padding: 18px; }
.dish-topline { display: flex; justify-content: space-between; gap: 8px; align-items: center; }
.category-tag, .match-tag { font-size: 10px; padding: 5px 8px; border-radius: 3px; background: #f2f0e9; color: #79725e; }
.match-tag { background: #e8f0e8; color: #43634b; }
.dish-body h3 { font-family: 'Playfair Display', Georgia, serif; font-size: 20px; font-weight: 600; margin: 12px 0 7px; color: #303c32; }
.description { font-size: 12px; line-height: 1.6; color: #88847a; min-height: 38px; margin: 0 0 15px; }
.dish-bottom { display: flex; justify-content: space-between; align-items: center; gap: 8px; border-top: 1px solid #f0ede7; padding-top: 13px; }
.price { color: #9a713f; font-size: 17px; }
.price small { font-size: 9px; font-weight: 500; }
.rating-control { display: flex; align-items: center; gap: 7px; color: #999184; font-size: 10px; }
.rating-control select { border: 1px solid #e5e0d6; border-radius: 4px; padding: 6px; background: #fff; color: #555; font-size: 11px; }
.score-breakdown { display: grid; gap: 6px; border-top: 1px solid #f0ede7; margin-top: 13px; padding-top: 12px; }
.score-breakdown div { display: flex; justify-content: space-between; color: #8b877d; font-size: 10px; }
.score-breakdown b { color: #3f5946; font-weight: 600; }
.model-banner { display: flex; justify-content: space-between; align-items: center; background: #edf0e9; border: 1px solid #e0e6da; padding: 16px 20px; border-radius: 6px; margin-bottom: 25px; }
.model-banner div { display: grid; gap: 5px; }
.model-banner b { color: #344d3c; font-size: 13px; }
.model-banner span { color: #777f72; font-size: 11px; }
.model-banner .model-status { color: #527451; font-size: 9px; letter-spacing: 1px; font-weight: 700; }
.notice { padding: 12px 15px; border-radius: 5px; margin-bottom: 20px; display: flex; justify-content: space-between; font-size: 13px; }
.notice button { border: 0; background: transparent; font-size: 18px; }
.success-notice { background: #e9f2e8; color: #365d3c; }
.error-notice { background: #f8e9e5; color: #994c3e; }
.empty-state { text-align: center; padding: 55px 20px; background: #fff; border: 1px dashed #dcd5c8; color: #817b70; border-radius: 7px; }
.account-panel { display: grid; grid-template-columns: 1fr 420px; gap: 70px; align-items: center; max-width: 950px; margin: 15px auto; }
.account-panel > div { padding: 20px 0; }
.account-benefit { color: #63725f; font-size: 13px; margin-top: 20px; }
.account-form, .preferences-panel { background: #fff; border: 1px solid #eee9df; border-radius: 7px; padding: 28px; box-shadow: 0 10px 35px #45391b08; }
.account-form h3, .preferences-panel h3 { margin: 0 0 17px; font-size: 17px; color: #344337; }
.account-form label, .budget-row label { display: grid; gap: 7px; font-size: 11px; color: #777166; margin-bottom: 15px; }
.account-form input, .budget-row input { border: 1px solid #e4dfd4; border-radius: 4px; padding: 12px; outline: none; width: 100%; }
.switch-mode { text-align: center; font-size: 11px; color: #8b8579; margin: 18px 0 0; }
.switch-mode button { border: 0; background: transparent; color: #8e683b; font-weight: 700; margin-left: 5px; }
.preferences-panel { max-width: 760px; }
.preferences-panel h3 { margin-top: 25px; }
.preferences-panel h3:first-child { margin-top: 0; }
.budget-row { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
.choice-grid { display: flex; flex-wrap: wrap; gap: 9px; }
.choice { position: relative; }
.choice input { position: absolute; opacity: 0; }
.choice span { display: block; padding: 9px 12px; border: 1px solid #e4dfd4; border-radius: 4px; color: #706c62; font-size: 11px; cursor: pointer; }
.choice input:checked + span { background: #e9efe8; color: #35523d; border-color: #8ba18a; }
.language-select { min-width: 180px; display: block; margin-bottom: 25px; }
footer { background: #202f27; color: #e8e5da; padding: 35px 8%; text-align: center; }
.footer-brand { font-family: 'Playfair Display', Georgia, serif; font-size: 21px; }
.footer-brand span { color: #c9b184; font-family: 'DM Sans', sans-serif; font-size: 11px; margin-left: 8px; }
footer p { color: #b5bcb1; font-size: 12px; }
footer small { color: #9da79a; font-size: 10px; }
@media (max-width: 850px) {
  .topbar { padding: 0 4%; }
  .hero { padding: 55px 7%; }
  .hero-decoration { right: -100px; opacity: .35; }
  .dish-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .account-panel { grid-template-columns: 1fr; gap: 15px; max-width: 520px; }
}
@media (max-width: 600px) {
  .topbar { height: auto; min-height: 70px; flex-wrap: wrap; padding: 13px 5%; gap: 8px; }
  .brand { font-size: 18px; }
  .main-nav { order: 3; width: 100%; justify-content: center; height: 38px; }
  .main-nav button { padding: 8px; font-size: 11px; }
  .user-greeting { display: none; }
  .hero { min-height: 360px; }
  .hero h1 { font-size: 43px; }
  .hero-decoration { right: -190px; }
  .content-section { padding: 45px 17px 60px; }
  .section-heading h2 { font-size: 32px; }
  .dish-grid { grid-template-columns: 1fr; }
  .filters { flex-direction: column; }
  .filters select { width: 100%; }
  .model-banner { align-items: start; gap: 12px; }
  .model-banner .model-status { text-align: right; }
  .budget-row { grid-template-columns: 1fr; gap: 0; }
  .account-form, .preferences-panel { padding: 20px; }
}
CSS

cat > frontend/vite.config.js <<'JS'
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
JS

cat > frontend/index.html <<'HTML'
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <meta name="theme-color" content="#263c32" />
    <meta name="description" content="GusteauBot - Personalized Hybrid Food Recommendation System" />
    <title>GusteauBot | Recommendation Cloud</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.jsx"></script>
  </body>
</html>
HTML

echo "========== BUILDING REACT APPLICATION =========="
cmd.exe /c "cd /d C:\Users\marya\Documents\GusteauBot Recommendation Cloud\frontend && npm run build"

echo "========== FRONTEND BUILD OUTPUT =========="
find frontend/dist -maxdepth 2 -type f -printf '%P\n'

echo "========== FRONTEND BUILD COMPLETED =========="
