<?php

declare(strict_types=1);

namespace Inilim\PhpMlNewClass;

use Inilim\IPDO\IPDOSQLite;
use Inilim\PhpMlNewClass\Classification\NaiveBayesSqlite;
use Inilim\Tool\ID;
use Inilim\Tool\Obj;
use Inilim\Tool\Other;
use Phpml\Classification\NaiveBayes;

/**
 * Create NaiveBayesSqlite from native NaiveBayes
 */
final class NBSFromNativeNB
{
    function __invoke(NaiveBayes $classifier, string $pathToFile): NaiveBayesSqlite
    {
        [$featureCount, $sampleCount] = Other::bindAndCall($classifier, function () {
            /** @var NaiveBayes $this */
            return [$this->featureCount, $this->sampleCount];
        });

        if ($featureCount === 0) {
            throw Obj::sprintfLogicException('$classifier not train');
        }

        $data = [
            'p' => null,
            'std' => null,
            'mean' => null,
            'discrete_prob' => null,
            'data_type' => null,
            'labels' => null,
            'samples' => null,
            'targets' => null,
        ];

        Other::bindAndCall($classifier, function () use (&$data) {
            /** @var NaiveBayes $this */
            $data['data_type'] = &$this->dataType;
            $data['discrete_prob'] = &$this->discreteProb;
            $data['labels'] = &$this->labels;
            $data['samples'] = &$this->samples;
            $data['targets'] = &$this->targets;
            $data['mean'] = &$this->mean;
            $data['std'] = &$this->std;
            $data['p'] = &$this->p;
        });

        $obj = \DI(NaiveBayesSqlite::class, [$pathToFile]);

        $ipdo = Other::bindAndCall($obj, function (
            int $featureCount,
            int $sampleCount,
            array $p,
            array $labels,
        ) {
            /** @var NaiveBayesSqlite $this */

            $this->featureCount = $featureCount;
            $this->sampleCount = $sampleCount;
            $this->p = $p;
            $this->labels = $labels;

            $this->clearDb($this->ipdo);

            return $this->ipdo;
        }, $featureCount, $sampleCount, $data['p'], $data['labels']);

        unset($data['p'], $data['labels']);

        $this
            ->addSamples($data, $ipdo)
            ->addTargets($data, $ipdo)
            ->addStd($data, $obj)
            ->addMean($data, $obj)
            ->addDataType($data, $obj)
            ->addDiscreteProb($data, $obj)
            // 
        ;

        unset($data);
        $ipdo->close();

        return $obj;
    }

    protected function addDiscreteProb(array &$data, NaiveBayesSqlite $obj): self
    {
        Other::bindAndCall($obj, function () use (&$data) {
            /** @var NaiveBayesSqlite $this */
            foreach ($data['discrete_prob'] as $label => &$array) {
                foreach ($array as $idx => &$value) {
                    $this->_setToTable(
                        'discrete_prob',
                        \json_encode([[\json_encode($value), $label, $idx]])
                    );
                }
            }
        });

        unset($data['discrete_prob']);

        return $this;
    }

    protected function addDataType(array &$data, NaiveBayesSqlite $obj): self
    {
        return $this->addToTable('data_type', $data, $obj);
    }

    protected function addMean(array &$data, NaiveBayesSqlite $obj): self
    {
        return $this->addToTable('mean', $data, $obj);
    }

    protected function addStd(array &$data, NaiveBayesSqlite $obj): self
    {
        return $this->addToTable('std', $data, $obj);
    }

    protected function addToTable(string $table, array &$data, NaiveBayesSqlite $obj): self
    {
        Other::bindAndCall($obj, function () use (&$data, $table) {
            /** @var NaiveBayesSqlite $this */
            foreach ($data[$table] as $label => &$array) {
                foreach ($array as $idx => &$value) {
                    $this->_setToTable(
                        $table,
                        \json_encode([[$value, $label, $idx]])
                    );
                }
            }
        });

        unset($data[$table]);

        return $this;
    }

    protected function addTargets(array &$data, IPDOSQLite $ipdo): self
    {
        $ipdo->transaction(static function (IPDOSQLite $ipdo) use (&$data) {
            foreach ($data['targets'] as $idx => $target) {
                $ipdo->exec('INSERT INTO targets (idx,[target]) VALUES ({idx},{target})', [
                    'idx' => $idx,
                    'target' => (string)$target,
                ]);
            }
        });

        unset($data['targets']);

        return $this;
    }

    protected function addSamples(array &$data, IPDOSQLite $ipdo): self
    {
        $ipdo->transaction(static function (IPDOSQLite $ipdo) use (&$data) {
            foreach ($data['samples'] as $idx => $sample) {
                $ipdo->exec('INSERT INTO samples (idx, [sample]) VALUES ({idx},{sample})', [
                    'idx'    => $idx,
                    'sample' => \json_encode($sample),
                ]);
            }
        });

        unset($data['samples']);

        return $this;
    }
}
