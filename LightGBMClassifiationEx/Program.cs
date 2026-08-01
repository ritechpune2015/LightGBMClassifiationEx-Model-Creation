using LightGBMClassifiationEx.Models;
using Microsoft.ML;

var mlcontext = new MLContext();
var data= mlcontext.Data.LoadFromTextFile<StudentInput>(@"d:\StudentPlacement.csv", hasHeader: true, separatorChar: ',');
var split = mlcontext.Data.TrainTestSplit(data, testFraction: 0.2);

var pipeline = mlcontext.Transforms.Concatenate("Features", new[] { "Marks", "Attendance", "CommunicationScore", "ProjectsCompleted"})
    .Append(mlcontext.BinaryClassification.Trainers.LightGbm(labelColumnName: "Placed", featureColumnName: "Features"));

var model = pipeline.Fit(split.TrainSet);

var predications=model.Transform(split.TestSet);

var metrics = mlcontext.BinaryClassification.Evaluate(predications, labelColumnName: "Placed");

Console.WriteLine($"Accuracy : {metrics.Accuracy}");
Console.WriteLine($"Precision : {metrics.PositivePrecision}");
Console.WriteLine($"Recall : {metrics.PositiveRecall}");
Console.WriteLine($"F1 Score : {metrics.F1Score}");
Console.WriteLine($"AUC : {metrics.AreaUnderRocCurve}");

mlcontext.Model.Save(model,split.TrainSet.Schema,"PlacementLightGBM.zip");

/*var predictionEngine =mlcontext.Model.CreatePredictionEngine<StudentInput, PlacementPrediction>(model);

var student =new StudentInput()
{
    Marks = 85,
    Attendance = 90,
    CommunicationScore = 9,
    ProjectsCompleted = 6
};

var res = predictionEngine.Predict(student);

Console.WriteLine($"Prediction : {res.Prediction}");
Console.WriteLine($"Probability : {res.Probability}");
Console.WriteLine($"Score : {res.Score}");
*/


