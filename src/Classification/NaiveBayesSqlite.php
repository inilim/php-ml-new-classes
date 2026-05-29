<?php

declare(strict_types=1);

namespace Inilim\PhpMlNewClass\Classification;

use Inilim\IPDO\Exception\IPDOException;
use Inilim\IPDO\IPDOSQLite;
use Inilim\Tool\Arr;
use Inilim\Tool\File;
use Inilim\Tool\FS;
use Inilim\Tool\ID;
use Inilim\Tool\Obj;
use Inilim\Tool\Time;
use Inilim\Tool\VD;
use Phpml\Exception\InvalidArgumentException;


final class NaiveBayesSqlite implements \Phpml\Classification\Classifier
{
    use \Phpml\Helper\Predictable {
        // делаем враппер, чтобы после каждого predict, делать pdo close()
        predict as protected __trait_predict;
    }

    const CONTINUOS = 1;
    const NOMINAL = 2;
    const EPSILON = 1e-10;

    protected const SQL_EXISTS = 'WITH t1 AS (
        SELECT
            e.value->>"$[0]" AS [value],
            e.value->>"$[1]" AS [label],
            e.value->>"$[2]" AS idx
        FROM json_each({array}) AS e
    )
    SELECT 1 as "0" FROM t1
    WHERE EXISTS (
        SELECT 1 FROM {{table}} AS e
        WHERE e.idx = t1.idx AND e.[label] = t1.[label]
    )';

    protected const SQL_INSERT = 'WITH t1 AS (
        SELECT
            e.value->>"$[0]" AS [value],
            e.value->>"$[1]" AS [label],
            e.value->>"$[2]" AS idx
        FROM json_each({array}) AS e
    )
    INSERT INTO {{table}} ([value], [label], idx)
    SELECT [value], [label], idx FROM t1';

    protected const SQL_UPDATE = 'WITH t1 AS (
        SELECT
            e.value->>"$[0]" AS [value],
            e.value->>"$[1]" AS [label],
            e.value->>"$[2]" AS idx
        FROM json_each({array}) AS e
    )
    UPDATE {{table}} AS target SET [value] = t1.[value] FROM t1
    WHERE target.idx = t1.idx AND target.[label] = t1.[label];';

    /**
     * @var array
     */
    protected array $p = [];
    protected int $sampleCount = 0;
    protected int $featureCount = 0;
    /**
     * @var array<int,string>
     */
    protected array $labels = [];

    protected IPDOSQLite $ipdo;

    function __construct(
        protected string $pathToFile
    ) {
        // File::put($pathToFileDb, '');

        if (!FS::isFile($pathToFile)) {
            File::put($pathToFile, '');
        }

        if (!FS::isFile($pathToFile)) {
            throw Obj::sprintfException('Failed create file db "%s"', [$pathToFile]);
        }

        $this->ipdo = \DI(IPDOSQLite::class, [$pathToFile]);
    }


    /**
     * @return mixed
     */
    public function predict(array $samples)
    {
        try {
            return $this->__trait_predict($samples);
        } finally {
            // INFO закрываем соединение PDO, его нельзя сериализовать
            $this->ipdo->close();
        }
    }

    /**
     * @param array<int,float[]> $samples
     * @param (int|string)[] $targets
     */
    function train(array $samples, array $targets): void
    {
        $this->trainFromIterator(new \ArrayIterator($samples), new \ArrayIterator($targets));
    }

    function trainFromIterator(\Iterator $samples, \Iterator $targets): void
    {
        try {
            if ($this->sampleCount === 0) {
                $this->_trainFirst($samples, $targets);
            } else {
                $this->_trainSecond($samples, $targets);
            }
        } finally {
            // INFO закрываем соединение PDO, его нельзя сериализовать
            $this->ipdo->close();
        }
    }

    protected function _trainFirst(\Iterator $samples, \Iterator $targets): void
    {
        $this->clearDb($this->ipdo);

        $this->sampleCount = $samples instanceof \Countable
            ? \count($samples)
            : \iterator_count($samples);

        $samples->rewind();
        $ipdo = $this->ipdo;

        $ipdo->transaction(function (IPDOSQLite $ipdo) use ($samples) {
            $flagFeatureCount = false;
            $idx = 0;
            foreach ($samples as $sample) {
                if ($flagFeatureCount === false) {
                    $this->featureCount = \count($sample);
                    $flagFeatureCount = true;
                }
                $ipdo->exec('INSERT INTO samples (idx, [sample]) VALUES ({idx},{sample})', [
                    'idx' => $idx++,
                    'sample' => \json_encode($sample),
                ]);
            }
        });
        unset($samples);

        $labels = [];
        $ipdo->transaction(static function (IPDOSQLite $ipdo) use (&$labels, $targets) {
            $idx = 0;
            foreach ($targets as $target) {
                $labels[(string)$target] = null;
                $ipdo->exec('INSERT INTO targets (idx,[target]) VALUES ({idx},{target})', [
                    'idx' => $idx++,
                    'target' => (string)$target,
                ]);
            }
        });
        unset($targets);

        $this->labels = \array_keys($labels);
        unset($labels);

        foreach ($this->labels as &$label) {
            $label = (string)$label;
            $count = $this->_getCountSamplesByLabel($label);
            $this->p[$label] = $count / $this->sampleCount;
            $this->calculateStatistics($label);
        }
    }

    protected function _trainSecond(\Iterator $samples, \Iterator $targets): void
    {
        $this->sampleCount += $samples instanceof \Countable
            ? \count($samples)
            : \iterator_count($samples);

        $samples->rewind();
        $ipdo = $this->ipdo;

        [$lastIdxSample] = $ipdo->exec('SELECT idx as "0" FROM samples ORDER BY idx DESC LIMIT 1', 1);
        [$lastIdxTarget] = $ipdo->exec('SELECT idx as "0" FROM targets ORDER BY idx DESC LIMIT 1', 1);
        /** 
         * @var int $lastIdxSample
         * @var int $lastIdxTarget
         */

        // next
        $lastIdxSample++;
        $lastIdxTarget++;

        // VD::de($lastIdxSample, $lastIdxTarget);

        // samples
        $ipdo->transaction(function (IPDOSQLite $ipdo) use ($samples, $lastIdxSample) {
            foreach ($samples as $sample) {
                $ipdo->exec('INSERT INTO samples (idx, [sample]) VALUES ({idx},{sample})', [
                    'idx' => $lastIdxSample++,
                    'sample' => \json_encode($sample),
                ]);
            }
        });
        unset($samples, $lastIdxSample);

        // targets
        $labels = [];
        $ipdo->transaction(static function (IPDOSQLite $ipdo) use (&$labels, $targets, $lastIdxTarget) {
            foreach ($targets as $target) {
                $labels[(string)$target] = null;
                $ipdo->exec('INSERT INTO targets (idx,[target]) VALUES ({idx},{target})', [
                    'idx' => $lastIdxTarget++,
                    'target' => (string)$target,
                ]);
            }
        });
        unset($targets, $lastIdxTarget);

        $this->labels = \array_merge($this->labels, \array_keys($labels));
        unset($labels);
        $this->labels = Arr::unique($this->labels);

        $ipdo->exec('DELETE FROM std');
        $ipdo->exec('DELETE FROM mean');
        $ipdo->exec('DELETE FROM discrete_prob');
        $ipdo->exec('DELETE FROM data_type');

        foreach ($this->labels as &$label) {
            $label = (string)$label;
            $count = $this->_getCountSamplesByLabel($label);
            $this->p[$label] = $count / $this->sampleCount;
            $this->calculateStatistics($label);
        }
    }

    /**
     * @return mixed
     */
    protected function predictSample(array $sample): mixed
    {
        // Use NaiveBayes assumption for each label using:
        //	P(label|features) = P(label) * P(feature0|label) * P(feature1|label) .... P(featureN|label)
        // Then compare probability for each class to determine which label is most likely
        $featureCount = $this->featureCount;
        if ($featureCount === 0) {
            throw Obj::sprintfLogicException('Predict allow after train');
        }


        $predictions = [];
        foreach ($this->labels as $label) {

            $p = $this->p[$label];
            for ($i = 0; $i < $featureCount; ++$i) {
                $p += $this->sampleProbability($sample, $i, $label);
            }

            $predictions[$label] = $p;
        }

        \arsort($predictions, \SORT_NUMERIC);
        \reset($predictions);

        // return \array_filter($predictions, static fn($v) => $v > 0);
        return \key($predictions);
    }

    // GET/SET

    protected function _getDataType(string $label, int $idx): float|null
    {
        $record = $this->ipdo->exec(
            'SELECT * FROM data_type WHERE idx = {idx} AND label = {label}',
            [
                'idx' => $idx,
                'label' => $label,
            ],
            1
        );
        if ($record === []) {
            return null;
        }
        return $record['value'];
    }

    protected function _setDataType(float|int $value, string $label, int $idx): self
    {
        // data_type
        $this->_setToTable(
            'data_type',
            \json_encode([[$value, $label, $idx]])
        );
        return $this;
    }

    protected function _getDiscreteProb(string $label, int $idx): array|float|int|null
    {
        $record = $this->ipdo->exec(
            'SELECT * FROM discrete_prob WHERE idx = {idx} AND label = {label}',
            [
                'idx' => $idx,
                'label' => $label,
            ],
            1
        );
        if ($record === []) {
            return null;
        }
        return \json_decode($record['value'], true);
    }

    protected function _setDiscreteProb(array|float|int $value, string $label, int $idx): self
    {
        // discrete_prob
        $this->_setToTable(
            'discrete_prob',
            \json_encode([[\json_encode($value), $label, $idx]])
        );
        return $this;
    }

    protected function _getStd(string $label, int $idx): float|int
    {
        $record = $this->ipdo->exec(
            'SELECT * FROM std WHERE idx = {idx} AND label = {label}',
            [
                'idx' => $idx,
                'label' => $label,
            ],
            1
        );

        if ($record === []) {
            throw Obj::sprintfException('Undefined record by label "%s" and idx "%s"', [$label, $idx]);
        }

        return $record['value'];
    }

    protected function _setStd(float|int $value, string $label, int $idx): self
    {
        // std
        $this->_setToTable(
            'std',
            \json_encode([[$value, $label, $idx]])
        );
        return $this;
    }

    protected function _getMean(string $label, int $idx): float|int
    {
        $record = $this->ipdo->exec(
            'SELECT * FROM mean WHERE idx = {idx} AND label = {label}',
            [
                'idx' => $idx,
                'label' => $label,
            ],
            1
        );
        if ($record === []) {
            throw Obj::sprintfException('Undefined record by label "%s" and idx "%s"', [$label, $idx]);
        }
        return $record['value'];
    }

    protected function _setMean(float|int $value, string $label, int $idx): self
    {
        // mean
        $this->_setToTable(
            'mean',
            \json_encode([[$value, $label, $idx]])
        );
        return $this;
    }

    protected function _setToTable(string $table, string $json): void
    {
        $values = [
            'array' => $json,
        ];

        $exists = $this->ipdo->exec(
            \strtr(self::SQL_EXISTS, ['{{table}}' => $table]),
            $values,
            1
        );

        if (($exists[0] ?? 0) == 1) {
            $this->ipdo->exec(
                \strtr(self::SQL_UPDATE, ['{{table}}' => $table]),
                $values,
            );
        } else {
            $this->ipdo->exec(
                \strtr(self::SQL_INSERT, ['{{table}}' => $table]),
                $values,
            );
        }
    }

    /**
     * Calculates vital statistics for each label & feature. Stores these
     * values in private array in order to avoid repeated calculation
     */
    protected function calculateStatistics(string $label): void
    {
        $featureCount = $this->featureCount;

        $this->ipdo->transaction(function () use ($label, $featureCount) {
            for ($i = 0; $i < $featureCount; ++$i) {
                $this
                    ->_setStd(0, $label, $i)
                    ->_setMean(0, $label, $i)
                    ->_setDataType(self::CONTINUOS, $label, $i)
                    ->_setDiscreteProb(self::CONTINUOS, $label, $i);
            }
        });

        $exception = null;
        $this->ipdo->transaction(function () use ($label, $featureCount, &$exception) {
            $is_numeric = \is_numeric(...);
            try {
                for ($i = 0; $i < $featureCount; ++$i) {
                    // $t1 = Time::unixMs();
                    // Get the values of nth column in the samples array
                    // Mean::arithmetic is called twice, can be optimized
                    $values = $this->_getSamplesByLabelIdx($label, $i);
                    $numValues = \count($values);

                    // if the values contain non-numeric data,
                    // then it should be treated as nominal/categorical/discrete column
                    if ($values !== \array_filter($values, $is_numeric)) {

                        $this->_setToTable(
                            'data_type',
                            \json_encode([[self::NOMINAL, $label, $i]])
                        );
                        // $this->_setDataType(self::NOMINAL, $label, $i);
                        $t = \array_count_values($values);
                        foreach ($t as &$item) {
                            $item = $item / $numValues;
                        }
                        $this->_setToTable(
                            'discrete_prob',
                            \json_encode([[\json_encode($t), $label, $i]])
                        );
                        // $this->_setDiscreteProb($t, $label, $i);
                    } else {
                        $this->_setToTable(
                            'mean',
                            \json_encode([[
                                \Phpml\Math\Statistic\Mean::arithmetic($values),
                                $label,
                                $i
                            ]])
                        );
                        // $this->_setMean(\Phpml\Math\Statistic\Mean::arithmetic($values), $label, $i);
                        // Add epsilon in order to avoid zero stdev
                        $this->_setToTable(
                            'std',
                            \json_encode([[
                                1e-10 + \Phpml\Math\Statistic\StandardDeviation::population($values, false),
                                $label,
                                $i
                            ]])
                        );
                        // $this->_setStd(1e-10 + \Phpml\Math\Statistic\StandardDeviation::population($values, false), $label, $i);
                    }

                    // echo Time::unixMs() - $t1 . PHP_EOL;
                } // for
            } catch (IPDOException $e) {
                throw $e;
            } catch (\Throwable $e) {
                $exception = $e;
            }
        });

        if ($exception !== null) {
            throw $exception;
        }
    }

    /**
     * Calculates the probability P(label|sample_n)
     */
    protected function sampleProbability(array $sample, int $feature, string $label): float
    {
        if (!isset($sample[$feature])) {
            throw new InvalidArgumentException('Missing feature. All samples must have equal number of features');
        }

        $itemDiscreteProb = $this->_getDiscreteProb($label, $feature);
        $itemDataType = $this->_getDataType($label, $feature);

        $value = $sample[$feature];
        if ($itemDataType == self::NOMINAL) {
            if (
                !isset($itemDiscreteProb[$value]) ||
                $itemDiscreteProb[$value] == 0
            ) {
                return self::EPSILON;
            }

            return $itemDiscreteProb[$value];
        }

        $std = $this->_getStd($label, $feature);
        $mean = $this->_getMean($label, $feature);

        // Calculate the probability density by use of normal/Gaussian distribution
        // Ref: https://en.wikipedia.org/wiki/Normal_distribution
        //
        // In order to avoid numerical errors because of small or zero values,
        // some libraries adopt taking log of calculations such as
        // scikit-learn did.
        // (See : https://github.com/scikit-learn/scikit-learn/blob/master/sklearn/naive_bayes.py)
        $pdf = -0.5 * \log(2.0 * \M_PI * $std * $std);
        $pdf -= 0.5 * (($value - $mean) ** 2) / ($std * $std);

        return $pdf;
    }

    /**
     * @return float[]
     */
    protected function _getSamplesByLabelIdx(string $label, int $idx): array
    {
        $samples = $this->ipdo->exec(
            'WITH t1 AS (
                SELECT idx FROM targets WHERE [target] = {label}
            )
            SELECT json_extract(s.[sample], "$[" || {idx} || "]") as "0" FROM samples AS s
            JOIN t1 ON s.idx = t1.idx',
            [
                'label' => $label,
                'idx' => $idx,
            ],
            2
        );

        return \array_column($samples, 0);
    }

    protected function _getCountSamplesByLabel(string $label): int
    {
        $count = $this->ipdo->exec(
            'SELECT count(*) as cnt FROM targets WHERE [target] = {label}',
            [
                'label' => $label
            ],
            1
        );

        return $count['cnt'];
    }

    protected function clearDb(IPDOSQLite $ipdo): void
    {
        $ipdo->close();
        $pathToFile = $ipdo->getNameDb();
        File::put($pathToFile, '');

        $tables = $ipdo->master('table');
        if ($tables !== []) {
            throw Obj::sprintfException('Failed clear db');
        }


        $fn = static function (): string {
            return \strtr(ID::uuidv4(), '-', '_');
        };

        $ipdo->exec('CREATE TABLE IF NOT EXISTS samples (
                idx INTEGER
                    PRIMARY KEY
                    NOT NULL,
                [sample] REAL
                    NOT NULL
            );');

        $ipdo->exec('CREATE TABLE IF NOT EXISTS targets (
                idx INTEGER
                    PRIMARY KEY
                    NOT NULL,
                [target] TEXT -- string
                    NOT NULL
            );');

        // CREATE INDEX idx_ ON table_name (idx);

        $ipdo->exec('CREATE TABLE IF NOT EXISTS std (
                idx INTEGER
                    NOT NULL,
                [label] TEXT
                    NOT NULL,
                [value] REAL
                    NOT NULL
            );');
        $ipdo->exec(\sprintf('CREATE INDEX IF NOT EXISTS idx_%s ON std (idx);', $fn()));

        $ipdo->exec('CREATE TABLE IF NOT EXISTS mean (
                idx INTEGER
                    NOT NULL,
                [label] TEXT
                    NOT NULL,
                [value] REAL
                    NOT NULL
            );');
        $ipdo->exec(\sprintf('CREATE INDEX IF NOT EXISTS idx_%s ON mean (idx);', $fn()));

        $ipdo->exec('CREATE TABLE IF NOT EXISTS data_type (
                idx INTEGER
                    NOT NULL,
                [label] TEXT
                    NOT NULL,
                [value] REAL
                    NOT NULL
            );');
        $ipdo->exec(\sprintf('CREATE INDEX IF NOT EXISTS idx_%s ON data_type (idx);', $fn()));

        $ipdo->exec('CREATE TABLE IF NOT EXISTS discrete_prob (
                idx INTEGER
                    NOT NULL,
                [label] TEXT
                    NOT NULL,
                [value] TEXT -- float[]|int|float
                    NOT NULL
            );');
        $ipdo->exec(\sprintf('CREATE INDEX IF NOT EXISTS idx_%s ON discrete_prob (idx);', $fn()));

        $ipdo->exec('PRAGMA journal_mode = WAL;');
    }
}
