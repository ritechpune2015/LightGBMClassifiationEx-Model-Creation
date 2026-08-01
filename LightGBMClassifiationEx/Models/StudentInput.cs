using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Text;

namespace LightGBMClassifiationEx.Models
{
    public class StudentInput
    {
        [LoadColumn(0)]
        public float Marks { get; set; }
        [LoadColumn(1)]
        public float Attendance { get; set; }
        [LoadColumn(2)]
        public float  CommunicationScore { get; set; }
        [LoadColumn(3)]
        public float ProjectsCompleted { get; set; }
        [LoadColumn(4)]
        public bool Placed { get; set; }
    }
}
