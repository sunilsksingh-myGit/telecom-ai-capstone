
-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE TRIM(city) IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND TRIM(name) LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;


-- name: q02_plan_summary
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscriber_count,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_monthly_charges_inr,
    ROUND(AVG(s.churned) * 100, 2) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s
    ON p.plan_id = s.plan_id
GROUP BY
    p.plan_id,
    p.plan_name
ORDER BY p.plan_id;


-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscriber_count,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_monthly_charges_inr,
    ROUND(AVG(s.churned) * 100, 2) AS churn_rate_pct
FROM plans AS p
LEFT JOIN subscribers AS s
    ON p.plan_id = s.plan_id
GROUP BY
    p.plan_id,
    p.plan_name
ORDER BY p.plan_id;


-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name,
    a.city,
    a.hours_before,
    a.hours_after
FROM agents AS a
LEFT JOIN tickets AS t
    ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;


-- name: q05_set_operations
WITH
billing_subscribers AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router_subscribers AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
)
SELECT
    (SELECT COUNT(*)
     FROM (
         SELECT subscriber_id FROM billing_subscribers
         UNION ALL
         SELECT subscriber_id FROM router_subscribers
     )) AS n_union_all,

    (SELECT COUNT(*)
     FROM (
         SELECT subscriber_id FROM billing_subscribers
         UNION
         SELECT subscriber_id FROM router_subscribers
     )) AS n_union,

    (SELECT COUNT(*)
     FROM (
         SELECT subscriber_id FROM billing_subscribers
         INTERSECT
         SELECT subscriber_id FROM router_subscribers
     )) AS n_intersect,

    (SELECT COUNT(*)
     FROM (
         SELECT subscriber_id FROM billing_subscribers
         EXCEPT
         SELECT subscriber_id FROM router_subscribers
     )) AS n_billing_only;


-- name: q06_slow_billing_subscribers
WITH billing_by_subscriber AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
slow_billing AS (
    SELECT
        subscriber_id,
        n_tickets,
        ROUND(avg_hours, 2) AS avg_hours
    FROM billing_by_subscriber
    WHERE avg_hours > (
        SELECT AVG(resolution_hours)
        FROM tickets
        WHERE category = 'billing'
          AND resolution_hours IS NOT NULL
    )
)
SELECT
    subscriber_id,
    n_tickets,
    avg_hours
FROM slow_billing
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;


-- name: q07_top_per_city
WITH normalized_subscribers AS (
    SELECT
        TRIM(city) AS city,
        subscriber_id,
        monthly_charges_inr
    FROM subscribers
),
ranked_subscribers AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,

        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,

        ROUND(
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ), 2
        ) AS city_avg_charges_inr

    FROM normalized_subscribers
)
SELECT *
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY city, row_num;




-- name: q08_usage_trend
WITH usage_windows AS (
    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS usage_sep_gb,

        ROUND(
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ), 2
        ) AS usage_3m_avg_gb

    FROM monthly_usage
)
SELECT
    subscriber_id,
    ROUND(data_gb, 2) AS usage_oct_gb,
    ROUND(usage_sep_gb, 2) AS usage_sep_gb,
    ROUND(
        (data_gb - usage_sep_gb) * 100.0
        / NULLIF(usage_sep_gb, 0), 2
    ) AS usage_change_pct,
    usage_3m_avg_gb
FROM usage_windows
WHERE month = '2026-10'
ORDER BY subscriber_id;


-- name: q09_features
WITH high_priority AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),

ticket_metrics AS (
    SELECT
        t.subscriber_id,
        COUNT(*) AS tickets_90d,
        ROUND(AVG(t.resolution_hours), 2) AS avg_resolution_hours,
        (
            SELECT hp.high_priority_tickets
            FROM high_priority AS hp
            WHERE hp.subscriber_id = t.subscriber_id
        ) AS high_priority_tickets
    FROM tickets AS t
    GROUP BY t.subscriber_id
),

usage_windows AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS usage_sep_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb
    FROM monthly_usage
)

SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    tm.tickets_90d,
    tm.avg_resolution_hours,
    tm.high_priority_tickets,
    ROUND(
        (uw.data_gb - uw.usage_sep_gb) * 100.0
        / NULLIF(uw.usage_sep_gb, 0), 2
    ) AS usage_change_pct,
    ROUND(uw.usage_3m_avg_gb, 2) AS usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned

FROM subscribers AS s
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
LEFT JOIN ticket_metrics AS tm
    ON s.subscriber_id = tm.subscriber_id
LEFT JOIN usage_windows AS uw
    ON s.subscriber_id = uw.subscriber_id
   AND uw.month = '2026-10'

ORDER BY s.subscriber_id;

