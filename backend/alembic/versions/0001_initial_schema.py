"""Initial StockSense v0.7 schema across all 12 tables."""
from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("username", sa.String(50), nullable=False, unique=True),
        sa.Column("name", sa.String(80)),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("branch", sa.String(40)),
        sa.Column("password_hash", sa.String(200), nullable=False),
    )
    op.create_table(
        "branches",
        sa.Column("name", sa.String(40), primary_key=True),
        sa.Column("region", sa.String(40)),
        sa.Column("tier", sa.String(20)),
        sa.Column("capacity_units", sa.Integer()),
        sa.Column("avg_daily_footfall", sa.Integer()),
    )
    op.create_table(
        "suppliers",
        sa.Column("id", sa.String(30), primary_key=True),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("category", sa.String(40)),
        sa.Column("lead_time_days", sa.Integer()),
        sa.Column("festival_lead_time_days", sa.Integer()),
        sa.Column("moq", sa.Integer()),
        sa.Column("reliability_pct", sa.Float()),
    )
    op.create_table(
        "products",
        sa.Column("name", sa.String(60), primary_key=True),
        sa.Column("category", sa.String(40)),
        sa.Column("supplier_id", sa.String(30)),
        sa.Column("unit_cost", sa.Float(), nullable=False),
        sa.Column("mrp", sa.Float(), nullable=False),
        sa.Column("moq", sa.Integer()),
        sa.Column("lead_time_days", sa.Integer()),
    )
    op.create_table(
        "sales",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("date", sa.Date(), index=True),
        sa.Column("branch", sa.String(40), index=True),
        sa.Column("product", sa.String(60), index=True),
        sa.Column("units", sa.Integer()),
        sa.Column("unit_price", sa.Float()),
        sa.Column("promo_flag", sa.Boolean()),
        sa.Column("holiday_flag", sa.Boolean()),
        sa.Column("stockout_flag", sa.Boolean()),
    )
    op.create_table(
        "inventory",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("branch", sa.String(40)),
        sa.Column("product", sa.String(60)),
        sa.Column("stock", sa.Integer()),
        sa.Column("pending", sa.Integer()),
        sa.UniqueConstraint("branch", "product"),
    )
    op.create_table(
        "events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("branch", sa.String(40)),
        sa.Column("product", sa.String(60)),
        sa.Column("name", sa.String(120)),
        sa.Column("uplift_pct", sa.Float()),
        sa.Column("created_by", sa.String(50)),
        sa.Column("created_at", sa.DateTime()),
    )
    op.create_table(
        "proposals",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("run_id", sa.Integer(), index=True),
        sa.Column("product", sa.String(60)),
        sa.Column("type", sa.String(20)),
        sa.Column("from_branch", sa.String(40)),
        sa.Column("to_branch", sa.String(40)),
        sa.Column("qty", sa.Integer()),
        sa.Column("status", sa.String(20)),
        sa.Column("reason", sa.String(2000)),
        sa.Column("unit_cost", sa.Float()),
        sa.Column("total_cost", sa.Float()),
        sa.Column("saved", sa.Float()),
        sa.Column("decided_by", sa.String(50)),
        sa.Column("note", sa.String(300)),
        sa.Column("created_at", sa.DateTime()),
    )
    op.create_table(
        "transfers",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("code", sa.String(20)),
        sa.Column("proposal_id", sa.Integer()),
        sa.Column("product", sa.String(60)),
        sa.Column("type", sa.String(20)),
        sa.Column("from_branch", sa.String(40)),
        sa.Column("to_branch", sa.String(40)),
        sa.Column("qty", sa.Integer()),
        sa.Column("cost", sa.Float()),
        sa.Column("saved", sa.Float()),
        sa.Column("status", sa.String(20)),
        sa.Column("created_at", sa.DateTime()),
    )
    op.create_table(
        "agent_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("run_id", sa.Integer(), unique=True, index=True),
        sa.Column("engine", sa.String(40)),
        sa.Column("llm_model", sa.String(120)),
        sa.Column("rag_backend", sa.String(80)),
        sa.Column("proposals_count", sa.Integer()),
        sa.Column("transfers_count", sa.Integer()),
        sa.Column("purchases_count", sa.Integer()),
        sa.Column("total_cost", sa.Float()),
        sa.Column("total_saved", sa.Float()),
        sa.Column("executive_summary", sa.Text()),
        sa.Column("trace_json", sa.Text()),
        sa.Column("created_by", sa.String(50)),
        sa.Column("created_at", sa.DateTime()),
    )
    op.create_table(
        "chat_messages",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("session_id", sa.String(80), index=True),
        sa.Column("username", sa.String(50), index=True),
        sa.Column("role", sa.String(20)),
        sa.Column("content", sa.Text()),
        sa.Column("tools_json", sa.Text()),
        sa.Column("sources_json", sa.Text()),
        sa.Column("trace_json", sa.Text()),
        sa.Column("blocked", sa.Boolean()),
        sa.Column("created_at", sa.DateTime()),
    )
    op.create_table(
        "audit_log",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("ts", sa.DateTime()),
        sa.Column("username", sa.String(50)),
        sa.Column("role", sa.String(20)),
        sa.Column("action", sa.String(200)),
        sa.Column("detail", sa.String(600)),
        sa.Column("allowed", sa.Boolean()),
    )


def downgrade() -> None:
    for tbl in (
        "audit_log", "chat_messages", "agent_runs", "transfers", "proposals",
        "events", "inventory", "sales", "products", "suppliers", "branches", "users",
    ):
        op.drop_table(tbl)
