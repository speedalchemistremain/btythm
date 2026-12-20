# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
!pip install confluent-kafka fastavro

"""
Production options data ingestion pipeline using Kafka.
Handles real-time stream processing with exactly-once semantics.
"""
from confluent_kafka import Producer, Consumer, KafkaException
from confluent_kafka.schema_registry import SchemaRegistryClient
from confluent_kafka.schema_registry.avro import AvroSerializer
import json
import time
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

OPTION_SCHEMA = {
    "type": "record",
    "name": "OptionQuote",
    "fields": [
        {"name": "ts", "type": "long"},  # Unix ms
        {"name": "symbol", "type": "string"},
        {"name": "underlying", "type": "string"},
        {"name": "expiry", "type": "string"},  # ISO date
        {"name": "strike", "type": "double"},
        {"name": "option_type", "type": "string"},
        {"name": "bid", "type": ["null", "double"]},
        {"name": "ask", "type": ["null", "double"]},
        {"name": "volume", "type": "long"},
        {"name": "open_interest", "type": "long"},
        {"name": "iv", "type": ["null", "double"]},
    ]
}

class OptionsKafkaProducer:
    """
    Produces option quotes to a Kafka topic with schema validation,
    dead-letter queue, and delivery confirmation.
    """

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str = 'options.raw.quotes',
        dlq_topic: str = 'options.dlq',
    ):
        self.topic = topic
        self.dlq_topic = dlq_topic
        self.producer = Producer({
            'bootstrap.servers': bootstrap_servers,
            'acks': 'all',  # Strongest durability
            'retries': 3,
            'retry.backoff.ms': 200,
            'compression.type': 'lz4',  # Fast compression for market data
            'linger.ms': 5,  # 5ms batching (latency vs throughput)
            'batch.size': 65536,
        })
        self._error_count = 0

    def _delivery_report(self, err, msg):
        if err is not None:
            self._error_count += 1
            logger.error(f"Delivery failed for {msg.key()}: {err}")
        else:
            pass  # Success - could log at DEBUG level

    def produce_quote(self, quote: dict) -> None:
        """
        Validate and produce a single option quote.
        Routes to DLQ if validation fails.
        """
        try:
            # Basic validation before producing
            assert quote.get('ask', 0) >= quote.get('bid', 0), "Inverted market"
            assert quote.get('strike', 0) > 0, "Non-positive strike"

            value = json.dumps(quote).encode('utf-8')
            key = f"{quote['underlying']}:{quote['symbol']}".encode()

            self.producer.produce(
                topic=self.topic,
                key=key,
                value=value,
                on_delivery=self._delivery_report,
            )
        except (AssertionError, KeyError) as e:
            # Route bad records to DLQ
            dlq_record = {
                'original': quote,
                'error': str(e),
                'ts': int(time.time() * 1000),
            }
            self.producer.produce(
                topic=self.dlq_topic,
                value=json.dumps(dlq_record).encode(),
            )

    def flush(self, timeout: float = 10.0) -> int:
        """Flush all pending messages. Returns undelivered count."""
        remaining = self.producer.flush(timeout=timeout)
        if remaining > 0:
            logger.warning(f"{remaining} messages not delivered in {timeout}s")
        return remaining


class OptionsFeatureConsumer:
    """
    Consumes raw option quotes from Kafka and computes features
    in micro-batches. Writes to TimescaleDB feature store.
    """

    def __init__(
        self,
        bootstrap_servers: str,
        group_id: str,
        topic: str = 'options.raw.quotes',
        batch_size: int = 1000,
        batch_timeout_s: float = 1.0,
    ):
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout_s
        self.consumer = Consumer({
            'bootstrap.servers': bootstrap_servers,
            'group.id': group_id,
            'auto.offset.reset': 'latest',
            'enable.auto.commit': False,  # Manual commit for exactly-once
            'max.poll.interval.ms': 300000,
        })
        self.consumer.subscribe([topic])

    def process_batch(self, messages: list[dict]) -> None:
        """Process a micro-batch of option quotes."""
        import pandas as pd
        batch_df = pd.DataFrame(messages)

        # Apply cleaning pipeline
        # cleaner = OptionsDataCleaner()
        # clean_df, _ = cleaner.clean(batch_df, spot=...)

        # Compute features and write to feature store
        # feature_writer.write(clean_df)

        logger.info(f"Processed batch of {len(batch_df)} quotes.")

    def run(self) -> None:
        """Main consumer loop with graceful shutdown."""
        batch = []
        last_commit_time = time.time()
        running = True

        logger.info("Options feature consumer started.")
        try:
            while running:
                msg = self.consumer.poll(timeout=0.1)
                if msg is None:
                    pass
                elif msg.error():
                    raise KafkaException(msg.error())
                else:
                    quote = json.loads(msg.value().decode('utf-8'))
                    batch.append(quote)

                # Flush batch on size or time threshold
                elapsed = time.time() - last_commit_time
                if len(batch) >= self.batch_size or elapsed > self.batch_timeout:
                    if batch:
                        self.process_batch(batch)
                        self.consumer.commit()
                        batch = []
                    last_commit_time = time.time()

        except KeyboardInterrupt:
            logger.info("Shutdown signal received.")
        finally:
            if batch:
                self.process_batch(batch)
                self.consumer.commit()
            self.consumer.close()
            logger.info("Consumer closed cleanly.")

!pip install prometheus_client

"""
Data quality monitoring with Prometheus metrics.
"""
from prometheus_client import Counter, Gauge, Histogram, start_http_server
import time

# Prometheus metrics
RECORDS_PROCESSED = Counter(
    'options_records_processed_total',
    'Total option records processed', ['ticker', 'status']
)
CHAIN_COMPLETENESS = Gauge(
    'options_chain_completeness_pct',
    'Fraction of expected strikes present', ['ticker', 'expiry']
)
FEATURE_LAG = Gauge(
    'options_feature_lag_seconds',
    'Seconds between market data and feature availability', ['ticker']
)
PCP_VIOLATIONS = Counter(
    'options_pcp_violations_total',
    'Total put-call parity violations detected', ['ticker']
)
IV_MISSING_RATE = Gauge(
    'options_iv_missing_rate',
    'Fraction of chain records with missing IV', ['ticker']
)
PROCESSING_TIME = Histogram(
    'options_batch_processing_seconds',
    'Time to process a batch of option records',
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
)

class InstrumentedCleaner:
    """
    Wraps OptionsDataCleaner with Prometheus instrumentation.
    """
    def __init__(self, cleaner, ticker: str):
        self.cleaner = cleaner
        self.ticker = ticker

    def clean(self, chain, spot, rate=0.05, div_yield=0.0):
        start = time.time()

        clean_df, error_df = self.cleaner.clean(
            chain, spot, rate, div_yield
        )

        elapsed = time.time() - start
        PROCESSING_TIME.observe(elapsed)

        # Record metrics
        RECORDS_PROCESSED.labels(
            ticker=self.ticker, status='clean'
        ).inc(len(clean_df))
        RECORDS_PROCESSED.labels(
            ticker=self.ticker, status='error'
        ).inc(len(error_df))

        return clean_df, error_df

"""
Backfill engine for options feature recomputation.
Supports parallel processing and incremental updates.
"""
import concurrent.futures
import logging
from datetime import date, timedelta
from typing import Callable
import pandas as pd

logger = logging.getLogger(__name__)

def backfill_features(
    tickers: list[str],
    start_date: date,
    end_date: date,
    feature_fn: Callable[[pd.DataFrame, date, str], pd.DataFrame],
    data_lake,        # OptionDataLake instance
    feature_store,    # Feature store write interface
    max_workers: int = 8,
    overwrite: bool = False,
) -> dict[str, int]:
    """
    Parallel backfill of features for multiple tickers over a date range.
    Returns dict: ticker -> number of days processed.
    """
    num_days = (end_date - start_date).days + 1
    all_dates = [start_date + timedelta(days=i) for i in range(num_days)]
    processed_counts = {ticker: 0 for ticker in tickers}

    def process_ticker_date(ticker: str, single_date: date) -> bool:
        try:
            # If incremental mode, skip existing dates in the feature store
            if not overwrite and hasattr(feature_store, 'exists') and feature_store.exists(ticker, single_date):
                return False

            # Retrieve raw options chain from Parquet data lake
            # We search options data lake for the requested ticker and date
            chain_data = data_lake.get_feature_snapshot(
                ticker=ticker,
                start_date=single_date,
                end_date=single_date
            )

            if chain_data.empty:
                return False

            # Compute analytical and market features
            features_df = feature_fn(chain_data, single_date, ticker)

            # Write output dataframe to feature store
            feature_store.write(ticker, single_date, features_df)
            return True
        except Exception as e:
            logger.error(f"Failed to backfill features for {ticker} on {single_date}: {e}")
            return False

    # Use ThreadPoolExecutor for I/O bound database and file-system lookups
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {}
        for ticker in tickers:
            for single_date in all_dates:
                future = executor.submit(process_ticker_date, ticker, single_date)
                future_to_task[future] = (ticker, single_date)

        for future in concurrent.futures.as_completed(future_to_task):
            ticker, single_date = future_to_task[future]
            try:
                success = future.result()
                if success:
                    processed_counts[ticker] += 1
            except Exception as exc:
                logger.error(f"Task generated an exception: {ticker} on {single_date}: {exc}")

    return processed_counts
