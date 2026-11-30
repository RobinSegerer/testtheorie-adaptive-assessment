# Adaptives Lernen HS26 (Pilot)

The existing competence test and its open case studies remain available under
"Bisheriger Kompetenztest". This additional mode contains 50 new single-choice
items based on lectures 1–10 (five per lecture, source page references in JSON).
The bank is a pilot draft; expert beta values are not empirical parameters.

## Setup (before exposing the course to students)

1. Use a dedicated Supabase project, preferably an institutionally approved EU
   region. In SQL Editor run supabase/setup_course_cat.sql once. The tables
   use a tt_cat_ prefix. Do not run destructive migrations on existing data.
2. Deploy this branch as a separate Streamlit app for testing. Main is unchanged.
3. Add these Streamlit secrets via the app settings, never commit them:

    SUPABASE_URL = "https://YOUR-PROJECT.supabase.co"
    SUPABASE_SERVER_KEY = "YOUR_SERVER_ONLY_SECRET_KEY"
    TT_CAT_COURSE_CODE = "LONG_RANDOM_COURSE_CODE"
    TT_CAT_ADMIN_CODE = "DIFFERENT_LONG_RANDOM_ADMIN_CODE"
    TT_CAT_CALIBRATION_VERSION = "expert-v1"
    TT_CAT_ROUND = "HS26-Runde-1"

A legacy service_role JWT also works, but keep it server-only. No client-side
access to the four database tables is granted. Do not use a service key from a
project containing unrelated sensitive data. No OpenAI key is needed for this
mode. The old mode uses its own OPENAI_API_KEY.

## Student experience

- Generated pseudonym and high-entropy recovery code; no email/name/student ID.
- Twenty items, exactly two from each lecture. Routing covers each lecture once,
  then near-information-optimal random selection with 20% exploratory sampling.
- Each response and the currently administered item are persisted. Tests resume
  after login using the recovery code. The response stores its original option
  ID, display order, beta, timing, selection rule, pre/post ability, posterior SD.
- EAP with standard normal prior; the item parameters are frozen for the
  duration of the attempt.
- Practice gives feedback immediately. Ranked mode gives feedback at the end
  and excludes previously answered items. One ranked attempt per pseudonym per
  round; best score across rounds with the same bank/parameter version.
- Score = round(500 + 100 * EAP). Identical rounded scores have tied rank.
  These scores are educational and provisional, not grades or validated norms.
  The fixed test length and blueprint improve comparability but cannot ensure
  validity; estimated uncertainty is still meaningful.
- The small bank limits how often a learner can compete with unseen items. Add
  reviewed items for additional rounds. A modified bank changes its hash and
  creates a separate score comparison group.

## Calibration

Open the lecturer panel after signing in and enter TT_CAT_ADMIN_CODE.
Download the response-level CSV; review item counts, correct/incorrect counts
and candidate estimates. The candidate fit uses only first ranked attempts
and excludes previous exposure to the same item. It fits a regularized 1PL
marginal maximum-likelihood model using a fixed N(0,1) latent distribution;
missing-by-design entries contribute no likelihood. Each item needs at least
30 observations, including at least five correct and five incorrect, and the
person-item incidence graph must be connected. These are minimum pilot rules,
not a sufficient sample-size determination.

The model is NOT validated automatically; review model fit, dimensionality,
local dependence, DIF, standard errors, population assumptions, and anchor
linking before releasing a parameter set. Save a reviewed version in the admin
panel and set TT_CAT_CALIBRATION_VERSION to its generated name in Streamlit
secrets. Set a new TT_CAT_ROUND. Old results remain separate, and historical
attempts use their frozen calibration. No 2PL/3PL fit or automated DIF tests yet.

## Security and deployment limitations

This is an educational low-stakes prototype. A course access code does not
verify student identity or prevent multiple pseudonyms. Public source code
includes the pilot bank and answer keys: do not use it for a high-stakes
assessment or a prize competition. For stronger integrity, move the bank
to private server-side storage and use institutional authentication.
Before launch, review institutional data-protection requirements, retention,
deletion and consent/participation procedures, recovery-code handling, rate
limiting, operational logs and concurrent-session behaviour. Never collect
real identities through the free-text legacy mode for this pilot.
No personal data should be collected before these checks and an integration test.
The new mode does not persist legacy open-case responses.
