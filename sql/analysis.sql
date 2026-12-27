CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    tenure_months INTEGER,
    contract TEXT,
    internet_service TEXT,
    tech_support TEXT,
    paperless_billing TEXT,
    payment_method TEXT,
    monthly_charge DECIMAL(10,2),
    total_charges DECIMAL(12,2),
    churn INTEGER
);

-- Portfolio KPIs
SELECT
    COUNT(*) AS customers,
    ROUND(AVG(churn) * 100, 2) AS churn_rate_pct,
    ROUND(SUM(monthly_charge), 2) AS monthly_revenue,
    ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charge ELSE 0 END), 2) AS churned_monthly_revenue
FROM customers;

-- Churn by contract
SELECT
    contract,
    COUNT(*) AS customers,
    ROUND(AVG(churn) * 100, 2) AS churn_rate_pct
FROM customers
GROUP BY contract
ORDER BY churn_rate_pct DESC;

-- Revenue at risk by segment
SELECT
    payment_method,
    COUNT(*) AS customers,
    ROUND(SUM(monthly_charge), 2) AS monthly_revenue,
    ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charge ELSE 0 END), 2) AS monthly_revenue_at_risk
FROM customers
GROUP BY payment_method
ORDER BY monthly_revenue_at_risk DESC;
