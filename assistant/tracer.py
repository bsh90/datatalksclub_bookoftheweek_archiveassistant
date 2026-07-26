from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
import sqlite3

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

class SQLiteSpanExporter(SpanExporter):

    def __init__(self, db_path="/data/traces.db"):
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS spans (
                    name TEXT,
                    start_time INTEGER,
                    end_time INTEGER,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cost REAL
                )
            """)
            conn.commit()

    def export(self, spans):
        with sqlite3.connect(self.db_path) as conn:
            for span in spans:
                attrs = dict(span.attributes or {})
                conn.execute(
                    "INSERT INTO spans VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        span.name,
                        span.start_time,
                        span.end_time,
                        attrs.get("input_tokens"),
                        attrs.get("output_tokens"),
                        attrs.get("cost"),
                    ),
                )
            conn.commit()
        return SpanExportResult.SUCCESS

    def shutdown(self):
        self.conn.close()

    def force_flush(self):
        return True

provider = TracerProvider()
provider.add_span_processor(
    SimpleSpanProcessor(SQLiteSpanExporter("/data/traces.db"))
)
trace.set_tracer_provider(provider)

tracer = trace.get_tracer("book-archive")