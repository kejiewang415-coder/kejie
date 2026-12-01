## CIS5560: Classification: Logic Regression in Spark ML

### Jongwook Woo (jwoo5@calstatela.edu), revised on 03/27/2020, 03/20/2019, 03/21/2018
Tested in Databricks CE's default cluster: Python 3 Spark 2.4.50 Scala 2.11

## Creating a Classification Model

In this exercise, you will implement a regression model using *Logistic Regression* that uses features of a complant. ***Logistic Regression*** is to classify the prediction, that is, if the response will be yes or no timely.

You should follow the steps below to build, train and test the model from the source data:

1. Build a schema of a source data for its Data Frame
2. Load the Source Data to the schema
3. Prepare the data with the features (input columns, output column as label)
4. Split the data using data.randomSplit(): Training and Testing
5. Transform the columns to a vector using VectorAssembler
6. set features and label from the vector
7. Build a ***LogisticRegression*** Model with the label and features
8. Train the model
9. Prepare the testing Data Frame with features and label from the vector; Rename label to trueLabel
10. Predict and test the testing Data Frame using the model trained at the step 8
11. Compare the predicted result and trueLabel


### Import Spark SQL and Spark ML Libraries

First, import the libraries you will need:
"""

from pyspark.sql.types import *
from pyspark.sql.functions import *

from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import VectorAssembler

"""### TODO 0: Load Source Data by replacing the following cell with the code of the example notebook
The data for this exercise is provided as a CSV file containing details of complants. The data includes specific characteristics (or *features*) for each complant, as well as a *label* column indicating  the timely response is yes or no.

You will load this data into a DataFrame and display it.
"""

# File location and type
file_location = "/Volumes/workspace/default/cis5560/complaints.csv"
file_type = "csv"

# CSV options
infer_schema = "true"
first_row_is_header = "true"
delimiter = ","

flightSchema = StructType([
        StructField("Date received", DateType(), False),
        StructField("Product", StringType(), False),
        StructField("Sub-product", StringType(), False),
        StructField("Issue", StringType(), False),
        StructField("Sub-issue", StringType(), False),
        StructField("Company public response", StringType(), False),
        StructField("Company", StringType(), False),
        StructField("State", StringType(), False),
        StructField("ZIP code", StringType(), False),
        StructField("Tags", StringType(), False),
        StructField("Submitted via", StringType(), False),
        StructField("Date sent to company", DateType(), False),
        StructField("Company response to consumer", StringType(), False),
        StructField("Timely response?", StringType(), False),
        StructField("Timely response?", StringType(), False),
        StructField("Complaint ID", IntegerType(), False),
])

df = spark.read.format(file_type) \
  .option("inferSchema", infer_schema) \
  .option("header", first_row_is_header) \
  .option("sep", delimiter) \
  .load(file_location)


display(df)

"""### Read csv file from DBFS (Databricks File Systems)

### TODO 1: follow the direction to read your table after upload it to Data at the left frame
### NOTE: See reference [[1](https://docs.databricks.com/user-guide/tables.html#create-a-table)]
1. After complants.csv file is added to the data of the left frame, create a table using the UI, especially, "Upload File"
1. Click "Create Table with UI > Preview Table" to view the table and Select the option as complants.csv has a header as the first row: __"First row is header"__
1. Change the data type of the table columns as shown in complantsSchema of the above cell
1. When you click on __create table__ button, remember the table name, for example, _complants_csv_
"""

from pyspark.ml.linalg import Vectors
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit,CrossValidator

"""The following should show your table name you created with inferSchmea option marked when you create it"""

# Commented out IPython magic to ensure Python compatibility.
# %fs ls

"""### Prepare the Data
Most modeling begins with exhaustive exploration and preparation of the data. In this example, you will simply select a subset of columns to use as *features* as well as the **ArrDelay** column, which will be the *label* your model will predict.
"""

# Create a view or table

temp_table_name = "complants_csv"

df.createOrReplaceTempView(temp_table_name)

"""### TODO 2: Assign the table name to data, which is created at TODO 1, using Spark SQL
#### _spark.sql("SELECT * FROM flights_csv")_,
```
data = spark.sql("SELECT * FROM flights_csv")
```
"""

df_data_2 = spark.sql("SELECT * FROM complants_csv") #df_data_1
#df_data_2 = spark.sql("SELECT * FROM flights_spr2020") #df_data_1

# Show the dataframe's datatypes
df_data_2.dtypes

"""## TODO 3: Assign the variable df_data_x to rdd_from_df, which is created at TODO 1
For example, when it is _df_data1,
```
data = df_data_1.select("DayofMonth",...
```
"""

data = df_data_2.select("Product", "Issue", "Company", "State",
                        col("Submitted via").alias("Submitted_via"),
                        col("Complaint ID").alias("Complaint_ID"),
                        (col("Timely response?") == "No").cast("Int").alias("Late"))

"""### Split the Data
It is common practice when building supervised machine learning models to split the source data, using some of it to train the model and reserving some to test the trained model. In this exercise, you will use 70% of the data for training, and reserve 30% for testing.
"""

splits = data.randomSplit([0.7, 0.3])
train = splits[0]
test = splits[1]
train_rows = train.count()
test_rows = test.count()
print("Training Rows:", train_rows, " Testing Rows:", test_rows)

"""### Prepare the Training Data
To train the regression model, you need a training data set that includes a vector of numeric features, and a label column. In this exercise, you will use the **FeatureHasher** class to transform the feature columns into a vector, and then rename the **Timely response?** column to **label**.
"""

from pyspark.ml.feature import FeatureHasher

# Complaints features are text, so hash them into a numeric feature vector
# (VectorAssembler is numeric-only; Complaint ID is an identifier, not a feature)
assembler = FeatureHasher(inputCols = ["Product", "Issue", "Company", "State", "Submitted_via"], outputCol="features")

training = assembler.transform(train).select(col("features"), col("Late").alias("label"))
training.show()

"""### Train a Classification Model
Next, you need to train a classification model using the training data. To do this, create an instance of the regression algorithm you want to use and use its **fit** method to train a model based on the training DataFrame. In this exercise, you will use a ***Logistic Regression*** algorithm - though you can use the same technique for any of the classification algorithms supported in the spark.ml API.
"""

lr = LogisticRegression(labelCol="label",featuresCol="features",maxIter=15,regParam=0.5)
# train a model based on the training DataFrame
model = lr.fit(training)

print("Model trained!")

"""### Prepare the Testing Data
Now that you have a trained model, you can test it using the testing data you reserved previously. First, you need to prepare the testing data in the same way as you did the training data by transforming the feature columns into a vector. This time you'll rename the **Timely response?** column to **trueLabel**.
"""

testing = assembler.transform(test).select(col("features"), col("Late").alias("trueLabel"))
testing.show()

"""### Test the Model
Now you're ready to use the **transform** method of the model to generate some predictions. You can use this approach to predict arrival delay for flights where the label is unknown; but in this case you are using the test data which includes a known true label value, so you can compare the predicted number of minutes late or early to the actual arrival delay.
"""

# apply testing Data Frame to the model trained above
prediction = model.transform(testing)

# show prediction (predicted value) and trueLabel (actual value)
predicted = prediction.select("features", "prediction", "probability", "trueLabel")
predicted.show(100)

"""Looking at the result, the **prediction** column contains the predicted value for the label, and the **trueLabel** column contains the actual known value from the testing data. It looks like there is some variance between the predictions and the actual values (the individual differences are referred to as *residuals*)- later in this course you'll learn how to measure the accuracy of a model.

__References__
1. https://docs.databricks.com/user-guide/tables.html#create-a-table
1. https://docs.databricks.com/user-guide/tables.html#view-table-details
1. https://docs.databricks.com/user-guide/tables.html#access-a-table
"""

tp = float(predicted.filter("prediction == 1.0 AND truelabel == 1").count())
fp = float(predicted.filter("prediction == 1.0 AND truelabel == 0").count())
tn = float(predicted.filter("prediction == 0.0 AND truelabel == 0").count())
fn = float(predicted.filter("prediction == 0.0 AND truelabel == 1").count())
precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
metrics = spark.createDataFrame([
 ("TP", tp),
 ("FP", fp),
 ("TN", tn),
 ("FN", fn),
 ("Precision", precision),
 ("Recall", recall)],["metric", "value"])

metrics.show(truncate=False)

evaluator = BinaryClassificationEvaluator(labelCol="trueLabel", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
auc = evaluator.evaluate(prediction)
print("AUC = ", auc)

"""### Use Cross Validation and TrainValidationSplit to evaluate data"""

from pyspark.ml import Pipeline

# Cross-validation pipeline: use a fitted-estimator INSTANCE (not the class),
# and label on the raw "Late" column since CV fits on the raw train data
lr_cv = LogisticRegression(labelCol="Late", featuresCol="features", maxIter=15, regParam=0.5)
pipeline = Pipeline(stages=[assembler, lr_cv])

paramGrid = ParamGridBuilder().addGrid(lr_cv.regParam, [0.1, 0.5]).build()
cv = CrossValidator(estimator=pipeline,
                    evaluator=BinaryClassificationEvaluator(labelCol="Late", rawPredictionCol="rawPrediction", metricName="areaUnderROC"),
                    estimatorParamMaps=paramGrid)

import os
os.environ['SPARKML_TEMP_DFS_PATH'] = '/Volumes/workspace/default/cis5560/'
model = cv.fit(train)

prediction = model.transform(test)
predicted = prediction.select("features", "prediction", "Late")
predicted.show(10)

tp = float(predicted.filter("prediction == 1.0 AND Late == 1").count())
fp = float(predicted.filter("prediction == 1.0 AND Late == 0").count())
tn = float(predicted.filter("prediction == 0.0 AND Late == 0").count())
fn = float(predicted.filter("prediction == 0.0 AND Late == 1").count())
metrics = spark.createDataFrame([
 ("TP", tp),
 ("FP", fp),
 ("TN", tn),
 ("FN", fn),
 ("Precision", tp / (tp + fp)),
 ("Recall", tp / (tp + fn))],["metric", "value"])

metrics.show(truncate=False)

TVB = TrainValidationSplit(estimator=pipeline,
                    evaluator=BinaryClassificationEvaluator(labelCol="Late", rawPredictionCol="rawPrediction", metricName="areaUnderROC"),
                    estimatorParamMaps=paramGrid, trainRatio=0.8)

model2 = TVB.fit(train)

prediction2 = model2.transform(test)
predicted2 = prediction2.select("features", "prediction", "Late")
predicted2.show(10)

tp2 = float(predicted2.filter("prediction == 1.0 AND Late == 1").count())
fp2 = float(predicted2.filter("prediction == 1.0 AND Late == 0").count())
tn2 = float(predicted2.filter("prediction == 0.0 AND Late == 0").count())
fn2 = float(predicted2.filter("prediction == 0.0 AND Late == 1").count())

metrics2 = spark.createDataFrame([
 ("TP", tp2),
 ("FP", fp2),
 ("TN", tn2),
 ("FN", fn2),
 ("Precision", tp2 / (tp2 + fp2)),
 ("Recall", tp2 / (tp2 + fn2))],["metric", "value"])
metrics2.show(truncate=False)

evaluator = BinaryClassificationEvaluator(labelCol="Late", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
auc = evaluator.evaluate(prediction)
print("CV test AUC:", evaluator.evaluate(prediction))
print("TVS test AUC:", evaluator.evaluate(
