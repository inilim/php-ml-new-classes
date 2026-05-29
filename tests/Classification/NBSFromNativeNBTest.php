<?php

declare(strict_types=1);

namespace Phpml\Tests\Classification;

use Inilim\PhpMlNewClass\Classification\NaiveBayesSqlite;
use Inilim\PhpMlNewClass\NBSFromNativeNB;
use Inilim\Tool\FS;
use Inilim\Tool\Path;
use Inilim\Tool\VD;
use Phpml\Classification\NaiveBayes;
use Phpml\Exception\InvalidArgumentException;
use Phpml\ModelManager;

class NBSFromNativeNBTest extends \PHPUnit\Framework\TestCase
{
    protected ?string $pathToFile = null;

    protected function setUp(): void
    {
        $this->pathToFile ??= Path::getProjectDirUsingComposer() . '/.sandbox/nbs.sqlite';
        FS::unlink($this->pathToFile);
    }

    protected function tearDown(): void
    {
        FS::unlink($this->pathToFile);
    }

    function testPredictSingleSample(): void
    {
        $samples = [[5, 1, 1], [1, 5, 1], [1, 1, 5]];
        $labels = ['a', 'b', 'c'];

        $classifier = new NaiveBayes;
        $classifier->train($samples, $labels);

        $newClassifier = new NBSFromNativeNB()->__invoke($classifier, $this->pathToFile);

        self::assertEquals('a', $newClassifier->predict([3, 1, 1]));
        self::assertEquals('b', $newClassifier->predict([1, 4, 1]));
        self::assertEquals('c', $newClassifier->predict([1, 1, 6]));
    }

    function testPredictArrayOfSamples(): void
    {
        $trainSamples = [[5, 1, 1], [1, 5, 1], [1, 1, 5]];
        $trainLabels = ['a', 'b', 'c'];

        $testSamples = [[3, 1, 1], [5, 1, 1], [4, 3, 8], [1, 1, 2], [2, 3, 2], [1, 2, 1], [9, 5, 1], [3, 1, 2]];
        $testLabels = ['a', 'a', 'c', 'c', 'b', 'b', 'a', 'a'];

        $classifier = new NaiveBayes;
        $classifier->train($trainSamples, $trainLabels);

        $newClassifier = new NBSFromNativeNB()->__invoke($classifier, $this->pathToFile);
        $predicted = $newClassifier->predict($testSamples);

        self::assertEquals($testLabels, $predicted);

        // Feed an extra set of training data.
        $samples = [[1, 1, 6]];
        $labels = ['d'];
        $newClassifier->train($samples, $labels);

        $testSamples = [[1, 1, 6], [5, 1, 1]];
        $testLabels = ['d', 'a'];
        self::assertEquals($testLabels, $newClassifier->predict($testSamples));
    }

    function testSaveAndRestore(): void
    {
        $trainSamples = [[5, 1, 1], [1, 5, 1], [1, 1, 5]];
        $trainLabels = ['a', 'b', 'c'];

        $testSamples = [[3, 1, 1], [5, 1, 1], [4, 3, 8]];

        $classifier = new NaiveBayes;
        $classifier->train($trainSamples, $trainLabels);

        $newClassifier = new NBSFromNativeNB()->__invoke($classifier, $this->pathToFile);

        $predicted = $newClassifier->predict($testSamples);

        $filename = 'naive-bayes-test-' . \random_int(100, 999) . '-' . \uniqid('', false);
        $filepath = (string) \tempnam(\sys_get_temp_dir(), $filename);
        $modelManager = new ModelManager();
        $modelManager->saveToFile($newClassifier, $filepath);

        $restoredClassifier = $modelManager->restoreFromFile($filepath);
        self::assertEquals($newClassifier, $restoredClassifier);
        self::assertEquals($predicted, $restoredClassifier->predict($testSamples));

        FS::unlink($filepath);
    }

    function testPredictSimpleNumericLabels(): void
    {
        $samples = [[5, 1, 1], [1, 5, 1], [1, 1, 5]];
        $labels = ['1996', '1997', '1998'];

        $classifier = new NaiveBayes;
        $classifier->train($samples, $labels);
        $newClassifier = new NBSFromNativeNB()->__invoke($classifier, $this->pathToFile);

        self::assertEquals('1996', $newClassifier->predict([3, 1, 1]));
        self::assertEquals('1997', $newClassifier->predict([1, 4, 1]));
        self::assertEquals('1998', $newClassifier->predict([1, 1, 6]));
    }

    function testPredictArrayOfSamplesNumericalLabels(): void
    {
        $trainSamples = [[5, 1, 1], [1, 5, 1], [1, 1, 5]];
        $trainLabels = ['1996', '1997', '1998'];

        $testSamples = [[3, 1, 1], [5, 1, 1], [4, 3, 8], [1, 1, 2], [2, 3, 2], [1, 2, 1], [9, 5, 1], [3, 1, 2]];
        $testLabels = ['1996', '1996', '1998', '1998', '1997', '1997', '1996', '1996'];

        $classifier = new NaiveBayes;
        $classifier->train($trainSamples, $trainLabels);
        $newClassifier = new NBSFromNativeNB()->__invoke($classifier, $this->pathToFile);

        $predicted = $newClassifier->predict($testSamples);

        self::assertEquals($testLabels, $predicted);

        // Feed an extra set of training data.
        $samples = [[1, 1, 6]];
        $labels = ['1999'];
        $newClassifier->train($samples, $labels);

        $testSamples = [[1, 1, 6], [5, 1, 1]];
        $testLabels = ['1999', '1996'];
        self::assertEquals($testLabels, $newClassifier->predict($testSamples));
    }

    function testSaveAndRestoreNumericLabels(): void
    {
        $trainSamples = [[5, 1, 1], [1, 5, 1], [1, 1, 5]];
        $trainLabels = ['1996', '1997', '1998'];

        $testSamples = [[3, 1, 1], [5, 1, 1], [4, 3, 8]];

        $classifier = new NaiveBayes;
        $classifier->train($trainSamples, $trainLabels);
        $newClassifier = new NBSFromNativeNB()->__invoke($classifier, $this->pathToFile);

        $predicted = $newClassifier->predict($testSamples);

        $filename = 'naive-bayes-test-' . \random_int(100, 999) . '-' . \uniqid('', false);
        $filepath = (string) \tempnam(\sys_get_temp_dir(), $filename);
        $modelManager = new ModelManager();
        $modelManager->saveToFile($newClassifier, $filepath);

        $restoredClassifier = $modelManager->restoreFromFile($filepath);
        self::assertEquals($newClassifier, $restoredClassifier);
        self::assertEquals($predicted, $restoredClassifier->predict($testSamples));

        FS::unlink($filepath);
    }

    function testInconsistentFeaturesInSamples(): void
    {
        $trainSamples = [[5, 1, 1], [1, 5, 1], [1, 1, 5]];
        $trainLabels = ['1996', '1997', '1998'];

        $testSamples = [[3, 1, 1], [5, 1], [4, 3, 8]];

        $classifier = new NaiveBayes;
        $classifier->train($trainSamples, $trainLabels);
        $newClassifier = new NBSFromNativeNB()->__invoke($classifier, $this->pathToFile);

        $this->expectException(InvalidArgumentException::class);

        $newClassifier->predict($testSamples);
    }
}
