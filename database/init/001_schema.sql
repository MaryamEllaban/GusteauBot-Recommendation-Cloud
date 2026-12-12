-- 1. Restaurant menu items
CREATE TABLE IF NOT EXISTS menu_items (
    item_id VARCHAR(20) PRIMARY KEY,
    name_en VARCHAR(255) NOT NULL,
    name_ar VARCHAR(255),
    category VARCHAR(100) NOT NULL,
    price_egp VARCHAR(50),
    price_min_egp NUMERIC(10,2),
    price_max_egp NUMERIC(10,2),
    description TEXT,
    source_page INTEGER,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. User accounts
CREATE TABLE IF NOT EXISTS users (
    user_id BIGSERIAL PRIMARY KEY,
    username VARCHAR(100) UNIQUE NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    age_group VARCHAR(30),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

-- 3. User preferences
CREATE TABLE IF NOT EXISTS user_preferences (
    user_id BIGINT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    budget_min_egp NUMERIC(10,2),
    budget_max_egp NUMERIC(10,2),
    preferred_categories TEXT[] NOT NULL DEFAULT '{}',
    dietary_preferences TEXT[] NOT NULL DEFAULT '{}',
    preferred_language VARCHAR(10) DEFAULT 'en',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (
        budget_min_egp IS NULL
        OR budget_max_egp IS NULL
        OR budget_min_egp <= budget_max_egp
    )
);

-- 4. User ratings
CREATE TABLE IF NOT EXISTS ratings (
    user_id BIGINT REFERENCES users(user_id) ON DELETE CASCADE,
    item_id VARCHAR(20) REFERENCES menu_items(item_id) ON DELETE CASCADE,
    rating SMALLINT NOT NULL CHECK (rating BETWEEN 1 AND 5),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, item_id)
);

-- 5. User interactions
CREATE TABLE IF NOT EXISTS interactions (
    interaction_id BIGSERIAL PRIMARY KEY,
    user_id BIGINT REFERENCES users(user_id) ON DELETE CASCADE,
    item_id VARCHAR(20) REFERENCES menu_items(item_id) ON DELETE SET NULL,
    event_type VARCHAR(30) NOT NULL CHECK (
        event_type IN (
            'view',
            'click',
            'favorite',
            'add_to_cart',
            'order',
            'purchase',
            'search'
        )
    ),
    details JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes for recommendation queries
CREATE INDEX IF NOT EXISTS idx_menu_category
    ON menu_items(category);

CREATE INDEX IF NOT EXISTS idx_ratings_item
    ON ratings(item_id);

CREATE INDEX IF NOT EXISTS idx_interactions_user
    ON interactions(user_id);

CREATE INDEX IF NOT EXISTS idx_interactions_item
    ON interactions(item_id);

CREATE INDEX IF NOT EXISTS idx_interactions_event
    ON interactions(event_type);
