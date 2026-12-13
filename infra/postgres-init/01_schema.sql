CREATE DATABASE langfuse;
\c hr
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
  id serial PRIMARY KEY,
  domain text NOT NULL,
  policy_version text NOT NULL,
  clause text NOT NULL,
  title text NOT NULL,
  text text NOT NULL,
  embedding vector(384) NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(title,'') || ' ' || coalesce(text,''))) STORED
);
CREATE INDEX IF NOT EXISTS ix_chunks_filter ON chunks(domain, policy_version);
CREATE INDEX IF NOT EXISTS ix_chunks_tsv ON chunks USING gin(tsv);

CREATE TABLE IF NOT EXISTS cost_log (
  id bigserial PRIMARY KEY,
  session_id text NOT NULL,
  turn int NOT NULL,
  stage text NOT NULL,
  tier int,
  model text,
  in_tokens int DEFAULT 0,
  out_tokens int DEFAULT 0,
  cost_inr double precision DEFAULT 0.0,
  latency_ms double precision DEFAULT 0.0,
  cache_hit int DEFAULT 0,
  domain text,
  policy_version text,
  config_id text,
  ts timestamptz DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_cost_session ON cost_log(session_id, turn);
CREATE INDEX IF NOT EXISTS ix_cost_config ON cost_log(config_id);
CREATE INDEX IF NOT EXISTS ix_cost_domain ON cost_log(domain);

CREATE TABLE IF NOT EXISTS cache (
  id serial PRIMARY KEY,
  domain text NOT NULL,
  grade text,
  category text,
  city_tier text,
  policy_version text NOT NULL,
  question text NOT NULL,
  answer text NOT NULL,
  source_clause text NOT NULL,
  embedding vector(384) NOT NULL,
  created_at timestamptz DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_cache_slots ON cache(domain, grade, category, city_tier, policy_version);

CREATE TABLE IF NOT EXISTS domain_versions (
  domain text PRIMARY KEY,
  active_version text NOT NULL,
  source_file text,
  has_rules boolean DEFAULT false,
  updated_at timestamptz DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_runs (
  id serial PRIMARY KEY,
  config_id text NOT NULL,
  domain text NOT NULL,
  policy_version text NOT NULL,
  price_date text NOT NULL,
  conversations int NOT NULL,
  turns int NOT NULL,
  accuracy double precision NOT NULL,
  groundedness double precision NOT NULL,
  retrieval_hit_rate double precision NOT NULL,
  refusal_accuracy double precision NOT NULL,
  wrong_cache_hits int DEFAULT 0,
  cost_per_conv_inr double precision NOT NULL,
  cost_per_correct_inr double precision NOT NULL,
  tier0_pct double precision DEFAULT 0.0,
  tier1_pct double precision DEFAULT 0.0,
  tier2_pct double precision DEFAULT 0.0,
  tier3_pct double precision DEFAULT 0.0,
  gate_passed boolean NOT NULL,
  details jsonb,
  created_at timestamptz DEFAULT now()
);
