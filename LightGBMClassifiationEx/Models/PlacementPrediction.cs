using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Text;

namespace LightGBMClassifiationEx.Models
{
    public class PlacementPrediction
    {
        [ColumnName("PredictedLabel")]
        public bool Prediction { get; set; }
        public float Probability { get; set; }
        public float Score { get; set; }
    }
}
