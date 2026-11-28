use native_tls::TlsConnector;
use postgres_native_tls::MakeTlsConnector;
use std::env;
use std::time::Duration;
use tokio_postgres::Client;

/// Categories written by the AUTOMATIC ingest paths (RSS worker, discovery,
/// browsing history). These are bulk and replaceable, so retention may delete them.
const AUTO_CATEGORIES: &[&str] = &["site_article", "site_headline", "discovery", "user_history"];

/// The memory layer's `kind` values (see `memory::schema::long_term_column`).
///
/// Rows written through the memory layer are ATLAS-generated summaries, so they
/// are bounded too. The old predicate filtered on `category` ONLY, so it could
/// not see a single memory-layer row — every such row grew without limit.
const MEMORY_KINDS: &[&str] = &["semantic", "episodic", "procedural"];

/// Categories retention must NEVER delete.
///
/// `/human-brain/teach` takes its `category` straight from the request body, so
/// `category` is CALLER-SUPPLIED and cannot be used as a trust boundary: a
/// human-taught row can legitimately arrive labelled `site_article`. Anything
/// carrying human signal is therefore protected by name, because it is the one
/// class of data ATLAS cannot regenerate and its loss is unrecoverable.
const PROTECTED_CATEGORIES: &[&str] = &[
    "conversation",
    "human_authored",
    "human_taught",
    "correction",
    "system_seed",
];

const MAX_AUTO_ROWS_PER_DB: i64 = 25_000;
const RETENTION_DAYS: i64 = 14;
const GC_INTERVAL_SECS: u64 = 6 * 60 * 60;

/// Apply deletions, or only report them?
///
/// DRY RUN BY DEFAULT. This predicate was both WIDENED (to cover the memory
/// layer's `kind` axis) and NARROWED (to protect human-authored rows). A wrong
/// DELETE here is unrecoverable, so the new predicate must be observed against
/// live data before it is allowed to act. Set `GC_APPLY=1` to actually delete.
fn apply_enabled() -> bool {
    matches!(env::var("GC_APPLY").as_deref(), Ok("1") | Ok("true") | Ok("TRUE"))
}

fn quoted(items: &[&str]) -> String {
    items.iter().map(|i| format!("'{i}'")).collect::<Vec<_>>().join(",")
}

/// The single WHERE clause shared by BOTH the count and the delete, so a dry run
/// reports exactly what a real run would do.
fn retention_predicate(cutoff: &str) -> String {
    format!(
        "(category IN ({}) OR kind IN ({})) \
         AND COALESCE(category, '') NOT IN ({}) \
         AND COALESCE(rl_reward_score, 0) <= 0 \
         AND last_updated < {cutoff}",
        quoted(AUTO_CATEGORIES),
        quoted(MEMORY_KINDS),
        quoted(PROTECTED_CATEGORIES)
    )
}

/// The row-cap predicate: which rows are above the per-database budget.
fn overflow_query() -> String {
    format!(
        "SELECT id FROM human_learning_vectors \
         WHERE category IN ({}) \
           AND COALESCE(category, '') NOT IN ({}) \
           AND COALESCE(rl_reward_score, 0) <= 0 \
         ORDER BY last_updated DESC \
         OFFSET {MAX_AUTO_ROWS_PER_DB}",
        quoted(AUTO_CATEGORIES),
        quoted(PROTECTED_CATEGORIES)
    )
}

async fn connect(url: &str) -> Result<Client, String> {
    let config = url.parse::<tokio_postgres::Config>().map_err(|e| e.to_string())?;
    let mut builder = TlsConnector::builder();
    builder.danger_accept_invalid_certs(true);
    let tls = MakeTlsConnector::new(builder.build().map_err(|e| e.to_string())?);
    let (client, connection) = config.connect(tls).await.map_err(|e| e.to_string())?;

    tokio::spawn(async move {
        if let Err(err) = connection.await {
            eprintln!("[Storage GC] Postgres connection closed: {err}");
        }
    });

    Ok(client)
}

async fn clean_database(url: &str, label: &str) {
    let client = match connect(url).await {
        Ok(client) => client,
        Err(err) => {
            eprintln!("[Storage GC] {label}: connection failed: {err}");
            return;
        }
    };

    let cutoff = format!(
        "EXTRACT(EPOCH FROM (NOW() - INTERVAL '{} days'))::BIGINT",
        RETENTION_DAYS
    );
    let predicate = retention_predicate(&cutoff);
    let overflow = overflow_query();
    let apply = apply_enabled();

    // ── 1. Age-based retention ───────────────────────────────────────────────
    if apply {
        let sql = format!("DELETE FROM human_learning_vectors WHERE {predicate}");
        match client.execute(sql.as_str(), &[]).await {
            Ok(count) => println!("[Storage GC] {label}: removed {count} stale learning rows"),
            Err(err) => eprintln!("[Storage GC] {label}: retention cleanup skipped: {err}"),
        }
    } else {
        // The SAME predicate, counted instead of applied.
        let sql =
            format!("SELECT COUNT(*)::BIGINT FROM human_learning_vectors WHERE {predicate}");
        match client.query_one(sql.as_str(), &[]).await {
            Ok(row) => {
                let n: i64 = row.get(0);
                println!("[Storage GC] {label}: DRY RUN — {n} stale row(s) WOULD be deleted");
            }
            Err(err) => eprintln!("[Storage GC] {label}: dry-run count skipped: {err}"),
        }
    }

    // ── 2. Per-database row cap ──────────────────────────────────────────────
    if apply {
        let sql = format!(
            "WITH overflow AS ({overflow}) \
             DELETE FROM human_learning_vectors WHERE id IN (SELECT id FROM overflow)"
        );
        match client.execute(sql.as_str(), &[]).await {
            Ok(count) if count > 0 => println!(
                "[Storage GC] {label}: removed {count} rows above the {MAX_AUTO_ROWS_PER_DB}-row cap"
            ),
            Ok(_) => {}
            Err(err) => eprintln!("[Storage GC] {label}: row-cap cleanup skipped: {err}"),
        }
    } else {
        let sql = format!("SELECT COUNT(*)::BIGINT FROM ({overflow}) AS over_cap");
        match client.query_one(sql.as_str(), &[]).await {
            Ok(row) => {
                let n: i64 = row.get(0);
                println!(
                    "[Storage GC] {label}: DRY RUN — {n} row(s) WOULD be removed by the {MAX_AUTO_ROWS_PER_DB}-row cap"
                );
            }
            Err(err) => eprintln!("[Storage GC] {label}: dry-run cap count skipped: {err}"),
        }
    }
}

#[tokio::main]
async fn main() {
    if !apply_enabled() {
        println!("[Storage GC] DRY RUN — no rows will be deleted. Set GC_APPLY=1 to execute.");
        println!("[Storage GC] Protected categories (never deleted): {}", quoted(PROTECTED_CATEGORIES));
    }
    let urls = (1..=6)
        .filter_map(|index| env::var(format!("NEON_DB_{index}")).ok())
        .filter(|url| !url.trim().is_empty())
        .collect::<Vec<_>>();

    if urls.is_empty() {
        eprintln!("[Storage GC] No NEON_DB_1..NEON_DB_6 variables configured; nothing to clean.");
        return;
    }

    loop {
        for (index, url) in urls.iter().enumerate() {
            clean_database(url, &format!("NEON_DB_{}", index + 1)).await;
        }

        tokio::time::sleep(Duration::from_secs(GC_INTERVAL_SECS)).await;
    }
}
