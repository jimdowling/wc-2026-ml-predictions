"""
World Cup 2026 — Superset Dashboard Builder
═════════════════════════════════════════════════════════════════════════════
Builds a published Superset dashboard over the feature groups produced by
batch_inference_wc2026.py:

  • wc2026_match_predictions v1  → match results (group + knockout, individual)
  • wc2026_group_standings   v2  → group standings + expected points (xPts)
  • wc2026_championship_odds  v2  → knockout / championship odds

Sections (mirroring the Streamlit app, plus individual results):
  KPIs → championship odds → group standings → group-stage match predictions →
  knockout bracket → 🇸🇪 Sweden's World Cup journey.

Tables show ALL rows (no row limit, pagination off) and chart cells are sized
generously so titles / first & last rows are not clipped.

Feature groups are read in Superset through Trino as
    delta.<project>_featurestore.<fg>_<version>
Charts / datasets / dashboard are created idempotently (replace-by-name).
"""

from __future__ import annotations

import json

import hopsworks

# ── Feature groups (name, version) ─────────────────────────────────────────────
PRED_FG,      PRED_VERSION      = "wc2026_match_predictions", 1
STANDINGS_FG, STANDINGS_VERSION = "wc2026_group_standings",   2
ODDS_FG,      ODDS_VERSION      = "wc2026_championship_odds",  2

SWEDEN          = "Sweden"
SWEDEN_ODDS_DS  = "wc2026_sweden_odds"          # pivoted virtual dataset (Sweden funnel)
DASHBOARD_TITLE = "World Cup 2026 — Tournament Predictions"

ROW_LIMIT_ALL = 100000     # effectively "no limit" — exceeds every table's row count


# ═══════════════════════════════════════════════════════════════════════════════
#  Superset REST helpers
# ═══════════════════════════════════════════════════════════════════════════════

def list_all(api, resource):
    items, page = [], 0
    while True:
        j = api._request("GET", f"/api/v1/{resource}/?q=(page:{page},page_size:100)")
        batch = j.get("result", [])
        items.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return items


def find_trino_db_id(api):
    for db in api.list_databases()["result"]:
        if "trino" in db.get("database_name", "").lower():
            return db["id"]
    raise RuntimeError("No Trino database connection found in Superset")


def ensure_dataset(api, database_id, schema, name, sql):
    """Create or update a virtual dataset so its SQL always matches the latest FG version."""
    for ds in list_all(api, "dataset"):
        if ds.get("table_name") == name and ds.get("schema") == schema:
            api.update_dataset(ds["id"], sql=sql)
            return ds["id"]
    return api.create_dataset(
        database_id=database_id, table_name=name, schema=schema, sql=sql,
    )["id"]


def replace_chart(api, slice_name, viz_type, datasource_id, params):
    for c in list_all(api, "chart"):
        if c.get("slice_name") == slice_name:
            api.delete_chart(c["id"])
    return api.create_chart(
        slice_name=slice_name, viz_type=viz_type, datasource_id=datasource_id,
        datasource_type="table", params=json.dumps(params),
    )["id"]


# ── Metric / filter / param builders ─────────────────────────────────────────────

COUNT_METRIC = {
    "expressionType": "SQL", "sqlExpression": "COUNT(*)",
    "label": "count", "optionName": "metric_count", "hasCustomLabel": True,
}


def simple_metric(col, agg="MAX", ctype="DOUBLE"):
    label = f"{agg.lower()}_{col}"
    return {
        "expressionType": "SIMPLE",
        "column": {"column_name": col, "type": ctype},
        "aggregate": agg, "label": label,
        "optionName": f"metric_{label}", "hasCustomLabel": True,
    }


def sql_filter(expr):
    return {"expressionType": "SQL", "sqlExpression": expr, "clause": "WHERE"}


def order_col(col, asc):
    return json.dumps([col, asc])


def raw_table(columns, order_by, where=None):
    """Raw-records table that shows ALL rows (no limit, pagination off)."""
    return {
        "viz_type": "table", "query_mode": "raw",
        "all_columns": columns,
        "adhoc_filters": [sql_filter(where)] if where else [],
        "row_limit": ROW_LIMIT_ALL,
        "order_by_cols": order_by,
        "show_cell_bars": True, "color_pn": False,
        "page_length": 0,                       # 0 = show all rows (scroll, no paging)
        "table_timestamp_format": "smart_date",
    }


def hbar(x_axis, metric, where=None, fmt=".1f"):
    """Horizontal categorical bar, sorted by the metric descending, all rows."""
    return {
        "viz_type": "echarts_timeseries_bar",
        "x_axis": x_axis, "x_axis_force_categorical": True,
        "metrics": [metric], "groupby": [],
        "adhoc_filters": [sql_filter(where)] if where else [],
        "row_limit": ROW_LIMIT_ALL,
        "orientation": "horizontal", "order_desc": True,
        "timeseries_limit_metric": metric,
        "x_axis_sort": metric["label"], "x_axis_sort_asc": False,
        "show_legend": False, "y_axis_format": fmt,
        "color_scheme": "supersetColors",
    }


def big_number(metric, subheader, fmt="SMART_NUMBER", where=None):
    return {
        "viz_type": "big_number_total", "metric": metric,
        "adhoc_filters": [sql_filter(where)] if where else [],
        "y_axis_format": fmt, "subheader": subheader,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Dashboard layout builder
# ═══════════════════════════════════════════════════════════════════════════════

def build_layout(title, rows, chart_ids, chart_slices):
    layout = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": [], "parents": ["ROOT_ID"]},
        "HEADER_ID": {"id": "HEADER_ID", "type": "HEADER", "meta": {"text": title}},
    }
    md_n = [0]

    def add_chart(key, w, h):
        nid = f"CHART-{key}"
        layout[nid] = {
            "type": "CHART", "id": nid, "children": [],
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"width": w, "height": h,
                     "chartId": chart_ids[key], "sliceName": chart_slices[key]},
        }
        return nid

    def add_markdown(code, w, h):
        md_n[0] += 1
        nid = f"MARKDOWN-{md_n[0]}"
        layout[nid] = {
            "type": "MARKDOWN", "id": nid, "children": [],
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"width": w, "height": h, "code": code},
        }
        return nid

    for i, row in enumerate(rows):
        rid = f"ROW-{i}"
        children = []
        for cell in row:
            if "chart" in cell:
                children.append(add_chart(cell["chart"], cell["width"], cell["height"]))
            else:
                children.append(add_markdown(cell["markdown"], cell["width"], cell["height"]))
        layout[rid] = {
            "type": "ROW", "id": rid, "children": children,
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }
        for c in children:
            layout[c]["parents"] = ["ROOT_ID", "GRID_ID", rid]
        layout["GRID_ID"]["children"].append(rid)

    return json.dumps(layout)


def ensure_dashboard(api, title, position_json, chart_ids):
    dashboard_id = next(
        (d["id"] for d in list_all(api, "dashboard")
         if d.get("dashboard_title") == title),
        None,
    )
    if dashboard_id is None:
        dashboard_id = api.create_dashboard(
            dashboard_title=title, published=True, position_json=position_json,
        )["id"]
    else:
        api.update_dashboard(
            dashboard_id, dashboard_title=title, published=True,
            position_json=position_json,
        )
    for cid in chart_ids.values():
        api.update_chart(cid, dashboards=[dashboard_id])
    return dashboard_id


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    project = hopsworks.login()
    api = project.get_superset_api()
    fs = project.get_feature_store()

    project_name = project.name.lower()
    schema = f"{project_name}_featurestore"
    trino_db_id = find_trino_db_id(api)
    print(f"Project '{project_name}'  ·  Trino DB id {trino_db_id}  ·  schema {schema}")

    def tbl(fg, ver):
        return f"delta.{schema}.{fg}_{ver}"

    ds_pred  = ensure_dataset(api, trino_db_id, schema, PRED_FG,      f"SELECT * FROM {tbl(PRED_FG, PRED_VERSION)}")
    ds_stand = ensure_dataset(api, trino_db_id, schema, STANDINGS_FG, f"SELECT * FROM {tbl(STANDINGS_FG, STANDINGS_VERSION)}")
    ds_odds  = ensure_dataset(api, trino_db_id, schema, ODDS_FG,      f"SELECT * FROM {tbl(ODDS_FG, ODDS_VERSION)}")

    # Pivot Sweden's round-by-round odds (wide → long) for a progression funnel.
    odds_tbl = tbl(ODDS_FG, ODDS_VERSION)
    sweden_odds_sql = " UNION ALL ".join(
        f"SELECT '{label}' AS round_label, {col} AS pct "
        f"FROM {odds_tbl} WHERE team = '{SWEDEN}'"
        for label, col in [
            ("1. Reach R16", "reach_r16_pct"),
            ("2. Reach QF",  "reach_qf_pct"),
            ("3. Reach SF",  "reach_sf_pct"),
            ("4. Reach Final", "reach_final_pct"),
            ("5. Win Cup",   "win_cup_pct"),
        ]
    )
    ds_swe_odds = ensure_dataset(api, trino_db_id, schema, SWEDEN_ODDS_DS, sweden_odds_sql)
    print(f"Datasets — pred:{ds_pred} stand:{ds_stand} odds:{ds_odds} sweden_odds:{ds_swe_odds}")

    # Dynamic markdown summary from the odds FG (champion + favourites)
    odds = fs.get_feature_group(ODDS_FG, version=ODDS_VERSION).read(dataframe_type="pandas")
    odds = odds.sort_values("win_cup_pct", ascending=False).reset_index(drop=True)
    champ_row = odds[odds["is_predicted_champion"]]
    champion = champ_row["team"].iloc[0] if len(champ_row) else odds["team"].iloc[0]
    fav_lines = "  ·  ".join(f"**{r.team}** {r.win_cup_pct:.1f}%" for r in odds.head(5).itertuples())
    summary_md = (
        f"# ⚽ World Cup 2026 — Tournament Predictions\n\n"
        f"XGBoost match-result model (`wc2026_match_result_xgb`) applied to every fixture, "
        f"rolled out **2000×** by Monte-Carlo to estimate how the tournament unfolds.\n\n"
        f"### 🏆 Most-likely champion: **{champion}**\n"
        f"**Title favourites:** {fav_lines}"
    )

    win_cup   = simple_metric("win_cup_pct")
    advance   = simple_metric("advance_pct")
    xpts      = simple_metric("expected_points")
    reach_r16 = simple_metric("reach_r16_pct")
    swe_pct   = simple_metric("pct")

    # ── Charts ──────────────────────────────────────────────────────────────────
    chart_ids, chart_slices = {}, {}

    def add(key, slice_name, **kw):
        chart_ids[key] = replace_chart(api, slice_name=slice_name, **kw)
        chart_slices[key] = slice_name

    # KPI tiles
    add("kpi_fixtures", "Fixtures Predicted", viz_type="big_number_total", datasource_id=ds_pred,
        params=big_number(COUNT_METRIC, "match results scored (group + knockout)"))
    add("kpi_winpct", "Title Favourite Win %", viz_type="big_number_total", datasource_id=ds_odds,
        params=big_number(win_cup, f"{champion} — most likely champion", fmt=".1f"))
    add("kpi_teams", "Qualified Teams", viz_type="big_number_total", datasource_id=ds_odds,
        params=big_number(COUNT_METRIC, "teams in the finals"))

    # Championship odds — bar (all teams with a chance) + favourites table
    add("champ_bar", "Championship Win Probability (%)", viz_type="echarts_timeseries_bar",
        datasource_id=ds_odds, params=hbar("team", win_cup, where="win_cup_pct > 0"))
    add("favorites", "Title Favourites — Round-by-Round", viz_type="table", datasource_id=ds_odds,
        params=raw_table(
            ["team", "reach_r16_pct", "reach_qf_pct", "reach_sf_pct", "reach_final_pct", "win_cup_pct"],
            [order_col("win_cup_pct", False)]))

    # Group standings — full table + advancement bar (all 48)
    add("standings", "Group Standings — Expected Points & Advancement", viz_type="table",
        datasource_id=ds_stand, params=raw_table(
            ["group_name", "team", "expected_points", "win_group_pct", "runner_up_pct",
             "best_third_pct", "advance_pct", "chalk_rank", "chalk_qualified"],
            [order_col("group_name", True), order_col("advance_pct", False)]))
    add("advance_bar", "Advancement Probability by Team (%)", viz_type="echarts_timeseries_bar",
        datasource_id=ds_stand, params=hbar("team", advance, fmt=".0f"))

    # Match results — every group-stage fixture + outcome split
    add("group_matches", "Group-Stage Match Predictions (all 72)", viz_type="table",
        datasource_id=ds_pred, params=raw_table(
            ["match_number", "group_name", "team_a", "team_b", "prob_team_a_win",
             "prob_draw", "prob_team_b_win", "predicted_winner", "confidence"],
            [order_col("match_number", True)], where="is_knockout = false"))
    add("outcome_pie", "Predicted Group-Stage Outcomes", viz_type="pie", datasource_id=ds_pred,
        params={"viz_type": "pie", "groupby": ["predicted_outcome"], "metric": COUNT_METRIC,
                "adhoc_filters": [sql_filter("is_knockout = false")], "row_limit": 10,
                "sort_by_metric": True, "show_legend": True, "label_type": "key_percent",
                "donut": True, "innerRadius": 40, "outerRadius": 70,
                "color_scheme": "supersetColors"})

    # Knockout bracket — every knockout fixture (all 32)
    add("knockout", "Knockout Bracket — Predicted Results (all 32)", viz_type="table",
        datasource_id=ds_pred, params=raw_table(
            ["match_number", "stage", "team_a", "team_b", "predicted_winner", "confidence", "city"],
            [order_col("match_number", True)], where="is_knockout = true"))

    # 🇸🇪 Sweden's journey — KPIs, matches, group F context, progression
    add("swe_xpts", "Sweden — Expected Group Points", viz_type="big_number_total",
        datasource_id=ds_stand, params=big_number(xpts, "expected points in Group F", fmt=".2f",
                                                   where=f"team = '{SWEDEN}'"))
    add("swe_advance", "Sweden — Advance %", viz_type="big_number_total",
        datasource_id=ds_stand, params=big_number(advance, "chance to reach the knockouts",
                                                   fmt=".1f", where=f"team = '{SWEDEN}'"))
    add("swe_r16", "Sweden — Reach R16 %", viz_type="big_number_total",
        datasource_id=ds_odds, params=big_number(reach_r16, "chance to reach the Round of 16",
                                                  fmt=".1f", where=f"team = '{SWEDEN}'"))
    add("swe_matches", "Sweden — Matches & Expected Results", viz_type="table", datasource_id=ds_pred,
        params=raw_table(
            ["match_number", "stage", "team_a", "team_b", "prob_team_a_win", "prob_draw",
             "prob_team_b_win", "predicted_winner", "confidence", "city"],
            [order_col("match_number", True)],
            where=f"team_a = '{SWEDEN}' OR team_b = '{SWEDEN}'"))
    add("swe_funnel", "Sweden — Tournament Progression Odds", viz_type="funnel",
        datasource_id=ds_swe_odds, params={
            "viz_type": "funnel", "groupby": ["round_label"], "metric": swe_pct,
            "adhoc_filters": [], "row_limit": 10, "sort_by_metric": True,
            "show_legend": True, "number_format": ".1f", "percent_format": ".0%",
            "color_scheme": "supersetColors"})
    add("swe_group", "Sweden — Group F Standing", viz_type="table", datasource_id=ds_stand,
        params=raw_table(
            ["group_name", "team", "expected_points", "win_group_pct", "runner_up_pct",
             "best_third_pct", "advance_pct", "chalk_rank", "chalk_qualified"],
            [order_col("advance_pct", False)], where="group_name = 'F'"))

    print(f"Created/updated {len(chart_ids)} charts.")

    # ── Layout (heights enlarged to avoid clipping; tables show all rows) ────────
    HDR = lambda txt: {"markdown": txt, "width": 12, "height": 6}
    rows = [
        [{"markdown": summary_md, "width": 12, "height": 24}],
        [{"chart": "kpi_fixtures", "width": 4, "height": 18},
         {"chart": "kpi_winpct",   "width": 4, "height": 18},
         {"chart": "kpi_teams",    "width": 4, "height": 18}],

        [HDR("## 🏆 Championship Odds")],
        [{"chart": "champ_bar", "width": 7, "height": 85},
         {"chart": "favorites", "width": 5, "height": 85}],

        [HDR("## 📊 Group Standings — Expected Points & Advancement")],
        [{"chart": "standings", "width": 12, "height": 95}],
        [{"chart": "advance_bar", "width": 12, "height": 115}],

        [HDR("## ⚽ Group-Stage Match Predictions (individual results)")],
        [{"chart": "group_matches", "width": 8, "height": 110},
         {"chart": "outcome_pie",   "width": 4, "height": 110}],

        [HDR("## 🥇 Knockout Bracket — Predicted Results")],
        [{"chart": "knockout", "width": 12, "height": 80}],

        [HDR("## 🇸🇪 Sweden's World Cup Journey")],
        [{"chart": "swe_xpts",    "width": 4, "height": 18},
         {"chart": "swe_advance", "width": 4, "height": 18},
         {"chart": "swe_r16",     "width": 4, "height": 18}],
        [{"chart": "swe_matches", "width": 8, "height": 55},
         {"chart": "swe_funnel",  "width": 4, "height": 55}],
        [{"chart": "swe_group", "width": 12, "height": 40}],
    ]
    position_json = build_layout(DASHBOARD_TITLE, rows, chart_ids, chart_slices)

    dashboard_id = ensure_dashboard(api, DASHBOARD_TITLE, position_json, chart_ids)

    print(f"\n✓ Dashboard ready — id {dashboard_id}")
    print(f"  https://hopsworks.ai.local/hopsworks-api/superset/superset/dashboard/{dashboard_id}/")


if __name__ == "__main__":
    main()
