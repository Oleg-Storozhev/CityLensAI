CREATE TABLE IF NOT EXISTS service_requests (
    unique_key TEXT PRIMARY KEY,
    created_date TIMESTAMP NOT NULL,
    closed_date TIMESTAMP,
    complaint_type TEXT,
    descriptor TEXT,
    borough TEXT,
    agency TEXT,
    status TEXT,
    incident_zip TEXT,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION
);

CREATE INDEX IF NOT EXISTS idx_requests_created_date
    ON service_requests (created_date);

CREATE INDEX IF NOT EXISTS idx_requests_borough
    ON service_requests (borough);

CREATE INDEX IF NOT EXISTS idx_requests_complaint_type
    ON service_requests (complaint_type);

CREATE INDEX IF NOT EXISTS idx_requests_borough_complaint
    ON service_requests (borough, complaint_type);