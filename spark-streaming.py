import logging
from cassandra.cluster import Cluster
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, udf
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType, BooleanType
import joblib

def create_keyspace(session):
    session.execute("""
        CREATE KEYSPACE IF NOT EXISTS spark_streams
        WITH replication = {'class': 'SimpleStrategy', 'replication_factor': '1'};
    """)
    print("Keyspace created successfully!")

def create_table(session):
    session.execute("""
        CREATE TABLE IF NOT EXISTS spark_streams.crypto_price (
        timestamp INT PRIMARY KEY,
        BTCUSDT TEXT,
        ETHUSDT TEXT,
        BNBUSDT TEXT,
        XRPUSDT TEXT,
        ADAUSDT TEXT,
        DOGEUSDT TEXT,
        is_anomaly BOOLEAN
    );
    """)
    print("Table created successfully!")

def create_spark_connection():
    s_conn = None
    try:
        s_conn = SparkSession.builder \
            .appName('SparkDataStreaming') \
            .config('spark.jars.packages', "com.datastax.spark:spark-cassandra-connector_2.13:3.4.1,"
                                           "org.apache.spark:spark-sql-kafka-0-10_2.13:3.4.1") \
            .config('spark.cassandra.connection.host', 'localhost') \
            .getOrCreate()
        s_conn.sparkContext.setLogLevel("ERROR")
        logging.info("Spark connection created successfully!")
    except Exception as e:
        logging.error(f"Couldn't create the spark session due to exception {e}")
    return s_conn

def connect_to_kafka(spark_conn):
    spark_df = None
    try:
        spark_df = spark_conn.readStream \
            .format('kafka') \
            .option('kafka.bootstrap.servers', 'localhost:9092') \
            .option('subscribe', 'cryptoData') \
            .option('startingOffsets', 'earliest') \
            .load()
        logging.info("kafka dataframe created successfully")
    except Exception as e:
        logging.warning(f"kafka dataframe could not be created because: {e}")
    return spark_df

def create_cassandra_connection():
    try:
        cluster = Cluster(['localhost'])
        cas_session = cluster.connect()
        return cas_session
    except Exception as e:
        logging.error(f"Could not create cassandra connection due to {e}")
        return None

def create_selection_df_from_kafka(spark_df):
    schema = StructType([
        StructField("timestamp", IntegerType(), False),
        StructField("BTCUSDT", StringType(), False),
        StructField("ETHUSDT", StringType(), False),
        StructField("BNBUSDT", StringType(), False),
        StructField("XRPUSDT", StringType(), False),
        StructField("ADAUSDT", StringType(), False),
        StructField("DOGEUSDT", StringType(), False)
    ])
    sel = spark_df.selectExpr("CAST(value AS STRING)") \
        .select(from_json(col('value'), schema).alias('data')).select("data.*")
    sel = sel.withColumn("BTCUSDT_float", col("BTCUSDT").cast(FloatType()))
    return sel

def load_model(path='isolation_forest_model.joblib'):
    """Loads a pre-trained model from a file."""
    try:
        return joblib.load(path)
    except FileNotFoundError:
        logging.error(f"Model file not found at {path}. Please train the model first.")
        return None

def predict_anomaly(model):
    def predict(price):
        if price is None:
            return False
        prediction = model.predict([[price]])
        return bool(prediction[0] == -1)
    return udf(predict, BooleanType())

if __name__ == "__main__":
    model = load_model()
    if model:
        spark_conn = create_spark_connection()
        if spark_conn:
            spark_df = connect_to_kafka(spark_conn)
            selection_df = create_selection_df_from_kafka(spark_df)
            session = create_cassandra_connection()
            if session:
                create_keyspace(session)
                create_table(session)
                
                # Apply the model to the streaming data
                anomaly_df = selection_df.withColumn("is_anomaly", predict_anomaly(model)(col("BTCUSDT_float")))
                
                # Select columns to write to Cassandra
                output_df = anomaly_df.select("timestamp", "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "is_anomaly")

                logging.info("Streaming is being started...")
                streaming_query = (output_df.writeStream.format("org.apache.spark.sql.cassandra")
                                   .option('checkpointLocation', '/tmp/checkpoint')
                                   .option('keyspace', 'spark_streams')
                                   .option('table', 'crypto_price')
                                   .start())
                streaming_query.awaitTermination()