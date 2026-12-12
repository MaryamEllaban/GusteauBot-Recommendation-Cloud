BEGIN;

ALTER TABLE users
ADD COLUMN IF NOT EXISTS gender VARCHAR(30);

ALTER TABLE users
ADD COLUMN IF NOT EXISTS is_synthetic BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE user_preferences
ADD COLUMN IF NOT EXISTS preferred_cuisines TEXT[] NOT NULL DEFAULT '{}';

CREATE INDEX IF NOT EXISTS idx_users_synthetic
ON users (user_id)
WHERE is_synthetic = TRUE;

COMMENT ON COLUMN users.gender IS
'Optional demographic gender field; may be undisclosed.';

COMMENT ON COLUMN users.is_synthetic IS
'TRUE for generated synthetic users; FALSE for other users.';

COMMENT ON COLUMN user_preferences.preferred_cuisines IS
'List of cuisines preferred by the user.';

COMMIT;
