using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;

namespace MatrixMultiplication
{
    /// <summary>
    /// Класс для выполнения различных вариантов перемножения матриц
    /// </summary>
    class MatrixMultiplier
    {
        // Импорт функций из Intel MKL для cblas_sgemm
        [DllImport("mkl_rt.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern void cblas_sgemm(int Order, int TransA, int TransB,
            int M, int N, int K, float alpha, float[] A, int lda,
            float[] B, int ldb, float beta, float[] C, int ldc);

        private const int CblasRowMajor = 101;
        private const int CblasNoTrans = 111;

        /// <summary>
        /// 1-й вариант: Классический алгоритм перемножения по формуле из линейной алгебры
        /// Сложность: O(n^3)
        /// </summary>
        public static float[,] MultiplyClassic(float[,] A, float[,] B)
        {
            int n = A.GetLength(0);
            float[,] C = new float[n, n];

            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    float sum = 0;
                    for (int k = 0; k < n; k++)
                    {
                        sum += A[i, k] * B[k, j];
                    }
                    C[i, j] = sum;
                }
            }
            return C;
        }

        /// <summary>
        /// 2-й вариант: Использование Intel MKL cblas_sgemm
        /// Требуется установленная Intel Math Kernel Library
        /// </summary>
        public static float[,] MultiplyMKL(float[,] A, float[,] B)
        {
            int n = A.GetLength(0);
            float[,] C = new float[n, n];

            // Конвертируем 2D массивы в 1D для передачи в MKL
            float[] flatA = new float[n * n];
            float[] flatB = new float[n * n];
            float[] flatC = new float[n * n];

            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    flatA[i * n + j] = A[i, j];
                    flatB[i * n + j] = B[i, j];
                }
            }

            float alpha = 1.0f;
            float beta = 0.0f;

            try
            {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    n, n, n, alpha, flatA, n, flatB, n, beta, flatC, n);
            }
            catch (DllNotFoundException)
            {
                Console.WriteLine("Ошибка: Intel MKL не найден. Используется оптимизированный алгоритм вместо MKL.");
                return MultiplyOptimized(A, B);
            }

            // Конвертируем обратно в 2D массив
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    C[i, j] = flatC[i * n + j];
                }
            }

            return C;
        }

        /// <summary>
        /// 3-й вариант: Оптимизированный алгоритм с кэшированием и разбиением на блоки
        /// Производительность не ниже 30% от MKL
        /// </summary>
        public static float[,] MultiplyOptimized(float[,] A, float[,] B)
        {
            int n = A.GetLength(0);
            float[,] C = new float[n, n];

            // Оптимальный размер блока для кэша L2/L3 (обычно 64-256)
            int blockSize = Math.Max(64, n / 16);
            blockSize = Math.Min(blockSize, 256);

            // Транспонирование матрицы B для улучшения локальности данных
            float[,] Bt = new float[n, n];
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    Bt[j, i] = B[i, j];
                }
            }

            // Блочное умножение с транспонированной B
            for (int ii = 0; ii < n; ii += blockSize)
            {
                int iMax = Math.Min(ii + blockSize, n);

                for (int jj = 0; jj < n; jj += blockSize)
                {
                    int jMax = Math.Min(jj + blockSize, n);

                    for (int kk = 0; kk < n; kk += blockSize)
                    {
                        int kMax = Math.Min(kk + blockSize, n);

                        // Умножение блоков
                        for (int i = ii; i < iMax; i++)
                        {
                            for (int k = kk; k < kMax; k++)
                            {
                                float aik = A[i, k];
                                if (aik == 0) continue;

                                for (int j = jj; j < jMax; j++)
                                {
                                    C[i, j] += aik * Bt[j, k];
                                }
                            }
                        }
                    }
                }
            }

            return C;
        }
    }

    /// <summary>
    /// Класс для тестирования производительности
    /// </summary>
    class PerformanceTester
    {
        private const int MATRIX_SIZE = 1024;
        // Я забыла снова вставить свою фамилию и группу ТТ надеюсь вы просмотрите вариант в гитхабе
private const string AUTHOR_NAME = "Иванова Ирина Геннадьевна";
    private const string GROUP_NUMBER = "090304-РПИб-о25";
        /// <summary>
        /// Генерация случайной матрицы заданного размера
        /// </summary>
        static float[,] GenerateRandomMatrix(int size)
        {
            float[,] matrix = new float[size, size];
            Random rand = new Random(42); // Фиксированный seed для воспроизводимости

            for (int i = 0; i < size; i++)
            {
                for (int j = 0; j < size; j++)
                {
                    matrix[i, j] = (float)rand.NextDouble() * 10;
                }
            }
            return matrix;
        }

        /// <summary>
        /// Сохранение матрицы в файл
        /// </summary>
        static void SaveMatrixToFile(float[,] matrix, string filename)
        {
            int size = matrix.GetLength(0);
            using (StreamWriter writer = new StreamWriter(filename))
            {
                writer.WriteLine(size);
                for (int i = 0; i < size; i++)
                {
                    for (int j = 0; j < size; j++)
                    {
                        writer.Write(matrix[i, j]);
                        if (j < size - 1) writer.Write(" ");
                    }
                    writer.WriteLine();
                }
            }
        }

        /// <summary>
        /// Загрузка матрицы из файла
        /// </summary>
        static float[,] LoadMatrixFromFile(string filename)
        {
            using (StreamReader reader = new StreamReader(filename))
            {
                int size = int.Parse(reader.ReadLine());
                float[,] matrix = new float[size, size];

                for (int i = 0; i < size; i++)
                {
                    string[] parts = reader.ReadLine().Trim().Split(' ');
                    for (int j = 0; j < size; j++)
                    {
                        matrix[i, j] = float.Parse(parts[j]);
                    }
                }
                return matrix;
            }
        }

        /// <summary>
        /// Проверка корректности результатов умножения
        /// </summary>
        static bool VerifyResults(float[,] C1, float[,] C2, float tolerance = 1e-3f)
        {
            int n = C1.GetLength(0);
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    if (Math.Abs(C1[i, j] - C2[i, j]) > tolerance)
                    {
                        Console.WriteLine($"Несовпадение в [{i},{j}]: {C1[i, j]} vs {C2[i, j]}");
                        return false;
                    }
                }
            }
            return true;
        }

        /// <summary>
        /// Оценка сложности алгоритма
        /// </summary>
        static double CalculateComplexity(int n)
        {
            return 2.0 * Math.Pow(n, 3);
        }

        /// <summary>
        /// Оценка производительности в MFLOPS
        /// </summary>
        static double CalculateMFLOPS(double complexity, double seconds)
        {
            return complexity / seconds * 1e-6;
        }

        /// <summary>
        /// Тестирование одного метода умножения
        /// </summary>
        static (double seconds, double mflops) TestMethod(
            Func<float[,], float[,], float[,]> multiplyFunc,
            float[,] A, float[,] B, string methodName)
        {
            Console.WriteLine($"\nТестирование: {methodName}");

            // Прогрев кэша
            var warmupResult = multiplyFunc(A, B);

            // Основное измерение
            Stopwatch stopwatch = Stopwatch.StartNew();
            var result = multiplyFunc(A, B);
            stopwatch.Stop();

            double seconds = stopwatch.Elapsed.TotalSeconds;
            double complexity = CalculateComplexity(MATRIX_SIZE);
            double mflops = CalculateMFLOPS(complexity, seconds);

            Console.WriteLine($"Время выполнения: {seconds:F4} секунд");
            Console.WriteLine($"Теоретическая сложность: {complexity:F2} операций");
            Console.WriteLine($"Производительность: {mflops:F2} MFLOPS");

            return (seconds, mflops);
        }

        static void Main(string[] args)
        {
            Console.WriteLine("=== Перемножение квадратных матриц 1024x1024 ===\n");

            // Инициализация матриц
            Console.Write("Выберите способ инициализации (1 - случайная генерация, 2 - из файла): ");
            string choice = Console.ReadLine();

            float[,] A, B;
            string matrixFileA = "matrix_A.txt";
            string matrixFileB = "matrix_B.txt";

            if (choice == "2")
            {
                try
                {
                    Console.WriteLine("Загрузка матриц из файлов...");
                    A = LoadMatrixFromFile(matrixFileA);
                    B = LoadMatrixFromFile(matrixFileB);
                    Console.WriteLine("Матрицы успешно загружены.");
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Ошибка загрузки файлов: {ex.Message}");
                    Console.WriteLine("Выполняется случайная генерация...");
                    A = GenerateRandomMatrix(MATRIX_SIZE);
                    B = GenerateRandomMatrix(MATRIX_SIZE);

                    // Сохраняем для последующего использования
                    SaveMatrixToFile(A, matrixFileA);
                    SaveMatrixToFile(B, matrixFileB);
                    Console.WriteLine($"Матрицы сохранены в файлы {matrixFileA} и {matrixFileB}");
                }
            }
            else
            {
                Console.WriteLine("Генерация случайных матриц...");
                A = GenerateRandomMatrix(MATRIX_SIZE);
                B = GenerateRandomMatrix(MATRIX_SIZE);

                // Сохраняем для последующего использования
                SaveMatrixToFile(A, matrixFileA);
                SaveMatrixToFile(B, matrixFileB);
                Console.WriteLine($"Матрицы сохранены в файлы {matrixFileA} и {matrixFileB}");
            }

            Console.WriteLine($"Размер матриц: {MATRIX_SIZE}x{MATRIX_SIZE}, тип элементов: float");

            // Тестирование всех трех вариантов
            var results = new List<(string name, double seconds, double mflops)>();

            // Вариант 1: Классический
            var (time1, mflops1) = TestMethod(MatrixMultiplier.MultiplyClassic, A, B, "Вариант 1: Классический алгоритм");
            results.Add(("Классический", time1, mflops1));

            // Вариант 2: Intel MKL
            var (time2, mflops2) = TestMethod(MatrixMultiplier.MultiplyMKL, A, B, "Вариант 2: Intel MKL cblas_sgemm");
            results.Add(("Intel MKL", time2, mflops2));

            // Вариант 3: Оптимизированный
            var (time3, mflops3) = TestMethod(MatrixMultiplier.MultiplyOptimized, A, B, "Вариант 3: Оптимизированный (блочный)");
            results.Add(("Оптимизированный", time3, mflops3));

            // Верификация результатов
            Console.WriteLine("\nВерификация результатов ");
            float[,] C1 = MatrixMultiplier.MultiplyClassic(A, B);
            float[,] C2 = MatrixMultiplier.MultiplyMKL(A, B);
            float[,] C3 = MatrixMultiplier.MultiplyOptimized(A, B);

            Console.Write("Сравнение классического и MKL: ");
            Console.WriteLine(VerifyResults(C1, C2) ? "Совпадают ✓" : "Не совпадают ✗");

            Console.Write("Сравнение классического и оптимизированного: ");
            Console.WriteLine(VerifyResults(C1, C3) ? "Совпадают ✓" : "Не совпадают ✗");

            // Сравнительный анализ
            Console.WriteLine("\n=== Сравнительный анализ ===");
            Console.WriteLine(" Алгоритм  Время (с) MFLOPS  Относительная производительность ");
          

            double mklMflops = results[1].mflops;
            foreach (var result in results)
            {
                double relativePerf = (result.mflops / mklMflops) * 100;
                Console.WriteLine($"| {result.name,-8} | {result.seconds,-9:F4} | {result.mflops,-7:F2} | {relativePerf,-32:F2}% |");
            }

            // Проверка условия по варианту 3
            double optRelativePerf = (mflops3 / mklMflops) * 100;
            if (optRelativePerf >= 30)
            {
                Console.WriteLine($"\n✓ Условие выполнено: Оптимизированный алгоритм достиг {optRelativePerf:F2}% производительности от MKL (требуется >=30%)");
            }
            else
            {
                Console.WriteLine($"\n✗ Условие не выполнено: Оптимизированный алгоритм достиг только {optRelativePerf:F2}% производительности от MKL (требуется >=30%)");
            }

            Console.WriteLine("\nНажмите любую клавишу для выхода...");
            Console.ReadKey();
        }
    }
}
